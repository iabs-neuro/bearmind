"""One inspection server per series: the manual-inspection window of the sessions that wait at the gate.

python -m bearmind inspect SERIES [SID] starts it, or reuses the running one. It is one long-lived Bokeh server
per series, so CaImAn and driada are imported once per series, not once per session. Its lock is
_bearmind/inspect.lock: the runner's OS-lock mechanism on a file of its own, so a server runs while a batch runs
and neither waits for the other. A browser tab opens one session at /?sid=<SID>; the page without sid lists
the waiting sessions as links. While a session is open, the next waiting one is prepared in a background thread,
so Next after Save results only builds the window. Save results writes the session's manual result
(SeriesPaths.manual_result) and records the gate decision "cleaned": the batch then picks the session up for
autoinspection. A save is refused when CNMF-E was recomputed after the session was opened. Without an open
browser tab for inspection.idle_exit_s the server stops and removes its lock. A session page shows the
calcium-wave hint (bearmind.wave) above the window when inspection.wave.warn_frac is set and the session's share
of wave frames, computed while the session is prepared and kept in its inspect cache with the contours, is above
it; nothing outside this page shows it.

Page texts are English and name only an exception's type and file: a Windows error text is localized, and the
series log keeps the whole text. Console lines are ASCII.
"""
from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
import socket
import sys
import threading
import time
import traceback
import weakref
import webbrowser
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from urllib.parse import quote

import numpy as np
import psutil
from bokeh.document import without_document_lock
from bokeh.layouts import column, row
from bokeh.models import Button, CheckboxGroup, Div, TextInput
from bokeh.server.server import Server
from tornado.ioloop import IOLoop, PeriodicCallback
from tornado.web import OutputTransform, StaticFileHandler

from bearmind import actions, artifact_hints, config, light_estimates, naming, provenance, registry, runner, wave
# the lock as other processes read it is in a module without Bokeh (the window imports it); its names stay here
from bearmind.inspect_lock import (UNREADABLE_LOCK_STALE_S, ServerState, _lock_info,  # noqa: F401
                                   same_process as _same_process, server_state, session_url)
from bearmind.paths import SeriesPaths
from bearmind.registry import State
from bearmind.stages import gate
from bearmind.timestamps import session_time_s

log = logging.getLogger("bearmind.inspect")

OK, BAD_INPUT, BUSY = 0, 2, 3

# --- texts: the page's (English) and the console's (ASCII) ---
TITLE = "{sid} - manual inspection"
INDEX_TITLE = "Manual inspection"
INDEX_HEAD = "Sessions waiting for manual inspection:"
NONE_WAITING = "No session waits for manual inspection."
NEXT_LABEL = "Next: {sid} →"
NO_MORE = "No more sessions wait for manual inspection."
OPEN_ELSEWHERE = "The remaining waiting session is open in another tab: {sids}."
OPEN_ELSEWHERE_MANY = "The remaining waiting sessions are open in other tabs: {sids}."
NONE_OPENABLE = "No other waiting session can be opened now; see the notes above."
SKIPPED = "{text} Next skips it."
OPENING = "Opening {sid}..."
SAVED = "Saved. Decision “cleaned” recorded for {sid}. This tab can be closed."
SAVED_NEXT = "Saved. Decision “cleaned” recorded for {sid}. Press Next for the next session, or close this tab."
CHANGED_SINCE_SAVE = "Changed since the last save: press Save results again."
SAVED_BEFORE = ("A result of {sid} was saved {when} by {who}. This window shows the CNMF-E output, not that "
                "result; Save results replaces it.")
CNMF_OUT_OF_DATE = ("CNMF-E of {sid} is out of date: the batch recomputes it, so a result saved here would not "
                    "count.")
NOT_SCHEDULABLE = ("{sid} cannot be scheduled now: {problem}. A result saved here may not count; fix the problem "
                   "in Monitor first.")
PROBLEM_MAX = 200  # characters of a scheduling problem on a page; Monitor and status show it whole
AUTOINSPECTED = "The CNMF-E output of {sid} is already autoinspected and cannot be inspected here."
# Save results refused because the estimates file or the CNMF-E record changed after the session was opened; "Open
# it again" only where a new page can open it now.
OUTDATED = "Result is outdated: CNMF-E was recomputed after this session was opened. Open it again."
OUTDATED_RUNNING = "Result is outdated: CNMF-E of this session is running again. Nothing was saved."
OUTDATED_RESET = ("Result is outdated: CNMF-E of this session was reset after it was opened; the batch recomputes "
                  "it. Nothing was saved.")
OUTDATED_FAILED = "Result is outdated: CNMF-E of this session was run again and failed. Nothing was saved."
OUTDATED_GONE = ("Result is outdated: the CNMF-E output this session was opened from is gone. Nothing was "
                 "saved.")
SAVE_FAILED = "Save failed: {what}. Details in the series log."
DECISION_FAILED = "Result file written, but the decision could not be recorded: {what}. Save again."
PROGRESS_SAVED = "Progress saved: {name}"
SIDE_FILES_FAILED = ("Side files of {sid} not all written: {what}. The decision stays; details in the series "
                     "log.")
SECOND_TAB = "{sid} is already open in another browser tab."
NOT_DONE = "CNMF-E of {sid} is not done yet."
UNKNOWN = "Unknown session {sid}."
SHORT_TIMESTAMPS = ("{sid} cannot be opened: it has {n_ts} timestamps for {n_frames} frames of traces. Check its "
                    "timestamps file, then rescan the series.")
PART_TIMESTAMPS = ("{sid} cannot be opened: a part of it has {n_frames} frames but {n_rows} timestamp rows. Rescan "
                   "the series.")
CANNOT_OPEN = "{sid} cannot be opened: {what}. Details in the series log."
# the calcium-wave hint (bearmind.wave.wave_text) is advice, not an error: a warning color, not red
WAVE_STYLE = {"background-color": "#fff3cd", "color": "#664d03", "border": "1px solid #ffda6a",
              "border-radius": "4px", "padding": "4px 8px"}

STARTED = "[OK] inspection server: {url}"
ALREADY_RUNNING = "[FAILED] an inspection server of this series is already running: {url}"
NOT_DONE_CONSOLE = "[FAILED] CNMF-E of {sid} is not done yet"

DEFAULT_FPS = 20  # timestamps come from the registry; make_app needs a value, which the first view ignores
# BLAS threads for the correlation matrix of a session being prepared (bm_examinator.prepare_session's threads):
# 1880 traces of an hour (FOF_F01_1D) take 4.4 s on the single thread the environment sets; more than 8 threads
# gain little on a matrix of that size.
PREPARE_THREADS = min(8, os.cpu_count() or 1)
TICK_MS = 500  # how often open tabs are counted and the lock is updated
# A page whose browser has not connected yet (the page is loading) holds its session this long; once connected,
# it holds the session while it is connected, so a reloaded tab is not refused as a second one.
CONNECT_GRACE_S = 15.0
# Bokeh discards a session this long after its last tab closed (its document and the window's copy of the
# estimates go with it).
UNUSED_SESSION_MS = 15_000
CHECK_UNUSED_MS = 5_000
# A stopping server waits for the side files it queued until they are written, saying so in the series log every
# SIDE_FILES_LOG_S, and at most SIDE_FILES_CAP_S: those of a session of 1880 components and 64 300 frames take
# about 90 s, and a few saves can queue behind one another. Past the cap the writers are stopped.
SIDE_FILES_LOG_S = 60
SIDE_FILES_CAP_S = 30 * 60
URL_WAIT_S = 10.0  # a server that holds the lock writes its address right after it listens
STOP_WAIT_S = SIDE_FILES_CAP_S + 60  # how long the inspect command waits for a stopping server to end
# A reload asks for the new page while the old page's websocket is still open (it closes a moment later): a
# session held by another tab is asked for again after this long, and refused only if that tab is still there.
RETRY_OPEN_MS = 1500


# --- small helpers ---

def _say(text: str) -> None:
    # paths and session names may hold letters a Windows console cannot encode
    print(str(text).encode("ascii", "backslashreplace").decode("ascii"), flush=True)


def _file_of(e) -> str | None:
    f = getattr(e, "filename2", None) or getattr(e, "filename", None)
    if isinstance(f, (str, bytes, os.PathLike)):
        return Path(os.fsdecode(f)).name
    return None


def page_error(e: BaseException) -> str:
    """What a page says of an error: its type and the file it concerns. The message itself stays out: a Windows
    error text is in the system's language, and a path can hold any letters; the series log has both."""
    what = getattr(e, "page_what", None)  # a side-file process's failure, as the process reported it
    if isinstance(what, str) and what:
        return what
    x = e.__cause__ if e.__cause__ is not None else e
    f = _file_of(x) or _file_of(e)
    return f"{type(x).__name__} on {f}" if f else type(x).__name__


_bm_module = None


def _bm():
    """bm_examinator, imported on first use: it imports CaImAn and driada (about 10 s), which the CLI's other
    commands and server_state must not pay for."""
    global _bm_module
    if _bm_module is None:
        root = str(provenance.REPO_ROOT)
        if root not in sys.path:  # it imports the repo's top-level modules (config, polygon, ...)
            sys.path.insert(0, root)
        try:
            # torch's shm.dll fails to load (WinError 127) when torch comes after what bm_examinator imports first
            import torch  # noqa: F401
        except ImportError:
            pass
        import bm_examinator
        _bm_module = bm_examinator
    return _bm_module


def wave_hint(frac: float | None, wave_cfg: dict) -> str | None:
    """The calcium-wave hint of a session page, or None: only when inspection.wave.warn_frac is set and the
    session's share of wave frames (None: not computed) is above it."""
    warn = wave_cfg.get("warn_frac")
    if warn is None or frac is None:
        return None
    try:
        warn, active_frac = float(warn), float(wave_cfg.get("active_frac", 0.3))
    except (TypeError, ValueError):
        # a mistyped value in the series config must not keep the session from opening: the hint is advice
        log.warning("inspection.wave has a value that is not a number: %r; no calcium-wave hint", wave_cfg)
        return None
    return wave.wave_text(frac, active_frac) if frac > warn else None


# --- waiting for the series' server (its lock is read by bearmind.inspect_lock) ---

def wait_ready(paths, start_timeout: float | None = None, stop_timeout: float | None = None,
               on_stopping=None, deadline: float | None = None) -> ServerState:
    """The server state once it is settled: available, or no server at all. A starting server is waited for
    start_timeout (URL_WAIT_S), a stopping one (it ends once the side files of its last saves are written)
    stop_timeout (STOP_WAIT_S), never past deadline (time.monotonic()); on_stopping(state) is called once
    before waiting for a stopping one. After the time it returns the state as it is then (not available)."""
    start_timeout = URL_WAIT_S if start_timeout is None else start_timeout
    stop_timeout = STOP_WAIT_S if stop_timeout is None else stop_timeout
    t0 = time.monotonic()
    told = False
    while True:
        st = server_state(paths)
        if st.available or not (st.starting or st.stopping):
            return st
        if st.stopping and not told and on_stopping is not None:
            on_stopping(st)
            told = True
        limit = t0 + (stop_timeout if st.stopping else start_timeout)
        if time.monotonic() >= (limit if deadline is None else min(limit, deadline)):
            return st
        time.sleep(0.1)


def wait_url(paths, timeout: float = URL_WAIT_S) -> str | None:
    """The address of the series' running server, waiting while it starts; None when none is available."""
    st = wait_ready(paths, timeout, timeout)
    return st.url if st.available else None


# --- what a prepared session must still match when it is opened or saved ---

@dataclass(frozen=True)
class _Stamp:
    """The estimates file and the CNMF-E record a session was loaded from; any change means CNMF-E ran again."""
    size: int | None
    mtime_ns: int | None
    cnmf_state: str | None
    cnmf_finished: str | None


def _estimates_file(paths, rec) -> Path:
    return gate._estimates_file(paths, rec)  # the gate's choice: R28 compares the result with this file


def _stamp_of(paths, rec) -> _Stamp:
    try:
        st = _estimates_file(paths, rec).stat()
        size, mtime = st.st_size, st.st_mtime_ns
    except OSError:
        size = mtime = None
    cnmf = rec.stages.get("cnmf")
    return _Stamp(size, mtime, cnmf.state.value if cnmf is not None else None,
                  cnmf.finished if cnmf is not None else None)


class _NotDone(Exception):
    def __init__(self, sid):
        super().__init__(sid)
        self.sid = sid


class _ShortTimestamps(Exception):
    def __init__(self, sid, n_ts, n_frames):
        super().__init__(f"{sid}: {n_ts} timestamps for {n_frames} frames")
        self.sid, self.n_ts, self.n_frames = sid, n_ts, n_frames


class _PartTimestamps(Exception):
    def __init__(self, sid, n_frames, n_rows):
        super().__init__(f"{sid}: a part has {n_frames} frames but {n_rows} timestamp rows")
        self.sid, self.n_frames, self.n_rows = sid, n_frames, n_rows


# LoadEstimates' refusal of timestamps shorter than the traces; the page names the two lengths, not the path
_SHORT_RE = re.compile(r"(\d+) timestamps for (\d+) frames$")
# session_timestamps' refusal of a part with fewer timestamp rows than frames (its message starts with a folder)
_PART_RE = re.compile(r"(\d+) frames but (\d+) timestamp rows; rescan the series$")
_SID_RE = re.compile(r"[\w-]+")


class _Remembered(Exception):
    """A failed preparation's error as the Preparer keeps it: its first line and page_what, the text a page shows
    of it (page_error), and none of its frames."""

    def __init__(self, message, page_what):
        super().__init__(message)
        self.page_what = page_what


def _frameless(e: BaseException):
    """A function making fresh copies of e that keep none of its frames: the frames of a failed build hold what
    it had loaded (the estimates, GBs), and a kept exception re-raised grows its traceback each time. The
    server's own errors are made again from their fields; any other becomes _Remembered."""
    if isinstance(e, _NotDone):
        sid = e.sid
        return lambda: _NotDone(sid)
    if isinstance(e, _ShortTimestamps):
        args = (e.sid, e.n_ts, e.n_frames)
        return lambda: _ShortTimestamps(*args)
    if isinstance(e, _PartTimestamps):
        args = (e.sid, e.n_frames, e.n_rows)
        return lambda: _PartTimestamps(*args)
    what = page_error(e)
    first = "".join(traceback.format_exception_only(type(e), e)).strip().splitlines()[0]
    message = f"{first} (remembered: it failed before, and nothing it depends on changed since)"
    return lambda: _Remembered(message, what)


def _when(iso: str) -> str:
    """A registry time as a page shows it: date, hours and minutes."""
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return str(iso)


def outdated_text(now: _Stamp) -> str:
    """Why Save results is refused when the stamp changed, by what CNMF-E is now: recomputed (a new page opens
    the new output), running, reset or failed (no page can open it now), or its output gone."""
    if now.cnmf_state == State.RUNNING.value:
        return OUTDATED_RUNNING
    if now.cnmf_state == State.FAILED.value:
        return OUTDATED_FAILED
    if now.cnmf_state != State.DONE.value:
        return OUTDATED_RESET
    return OUTDATED if now.size is not None else OUTDATED_GONE


# --- background preparation ---

class Preparer:
    """Prepares sessions in one background thread, one at a time, and holds at most one prepared session (an
    hour-long one is hundreds of MB).

    build(sid) -> PreparedSession with .stamp; stamp(sid) -> the current stamp. take() hands the prepared
    session over, or waits for the one being prepared, or prepares it in the caller's thread; a prepared session
    whose stamp changed meanwhile (CNMF-E ran again) is prepared again. A session is built by one thread at a
    time: a take() while another caller builds it waits for that build and gets its result.

    A failed preparation is remembered with failure_key(sid) (default: the stamp) taken before it began: until
    that key changes, prepare() skips the session and take() raises the same error at once, without reading the
    estimates again (a session that cannot be opened would otherwise be read again on every Next)."""

    def __init__(self, build, stamp, failure_key=None):
        self._build, self._stamp = build, stamp
        self._failure_key = failure_key or stamp
        self._cv = threading.Condition()
        self._wanted: str | None = None
        self._busy: str | None = None
        self._ready: dict = {}
        self._failed: dict = {}  # sid -> (failure key before its build, _frameless copies of its error)
        self._calls: dict = {}  # sid -> {"done", "prep"} of a build take() runs in a caller's thread now
        self._closed = False
        self._thread = threading.Thread(target=self._work, name="bearmind-inspect-prepare", daemon=True)
        self._thread.start()

    @property
    def prepared(self) -> str | None:
        with self._cv:
            return next(iter(self._ready), None)

    def failed(self, sid: str):
        """A fresh copy of the error of sid's last preparation when it failed and nothing it depends on changed
        since; else None."""
        with self._cv:
            remembered = self._failed.get(sid)
        if remembered is None:
            return None
        try:
            key = self._failure_key(sid)
        except Exception:
            return None  # cannot tell: a new attempt says what is wrong now
        return remembered[1]() if key == remembered[0] else None

    def prepare(self, sid: str) -> None:
        with self._cv:
            if self._closed or sid in self._ready or sid == self._busy or sid in self._calls:
                return
        if self.failed(sid) is not None:
            return
        with self._cv:
            if self._closed or sid in self._ready or sid == self._busy or sid in self._calls:
                return
            self._wanted = sid
            self._cv.notify_all()

    def _build_noted(self, sid: str):
        """build(sid), remembering a failure with the failure key taken before the build began."""
        try:
            key = self._failure_key(sid)
        except Exception:
            key = None
        try:
            prep = self._build(sid)
        except Exception as e:
            if key is not None:
                with self._cv:
                    self._failed[sid] = (key, _frameless(e))
            raise
        with self._cv:
            self._failed.pop(sid, None)
        return prep

    def give_back(self, sid: str, prep) -> None:
        """A session taken but not shown (the page changed meanwhile) is prepared again for a later take(), unless
        another one is prepared already or the Preparer is closed; then it is dropped."""
        with self._cv:
            if not self._closed and not self._ready and self._busy is None:
                self._ready = {sid: prep}
                self._cv.notify_all()

    def take_ready(self, sid: str):
        """The prepared session of sid when it is ready now and its stamp still holds, handed over at once;
        None otherwise (being prepared, not prepared, or out of date): never waits, never builds."""
        with self._cv:
            prep = self._ready.get(sid)
        if prep is None:
            return None
        try:
            current = getattr(prep, "source_key", prep.stamp) == self._stamp(sid)
        except Exception:
            return None  # take() reads the stamp again and shows its error
        with self._cv:
            if not current or self._ready.get(sid) is not prep:
                return None
            del self._ready[sid]
        return prep

    def take(self, sid: str):
        with self._cv:
            while self._busy == sid:
                self._cv.wait()
            if self._wanted == sid:
                self._wanted = None  # not started yet: prepared here, now
            prep = self._ready.pop(sid, None)
        if prep is not None and getattr(prep, "source_key", prep.stamp) == self._stamp(sid):
            return prep
        while True:
            e = self.failed(sid)
            if e is not None:
                raise e
            with self._cv:
                call = self._calls.get(sid)
                mine = call is None
                if mine:
                    call = self._calls[sid] = {"done": threading.Event(), "prep": None}
            if mine:
                break
            # another page builds sid now (a reload while the page said "Opening"): its result, not a second build
            # of GBs at once writing the same inspect cache
            call["done"].wait()
            if call["prep"] is not None:
                return call["prep"]
            # it failed: remembered above, unless its failure key could not be read; then built here
        try:
            call["prep"] = self._build_noted(sid)
            return call["prep"]
        finally:
            with self._cv:
                del self._calls[sid]
            call["done"].set()

    def _work(self):
        while True:
            with self._cv:
                while not self._closed and self._wanted is None:
                    self._cv.wait()
                if self._closed:
                    return
                sid, self._wanted = self._wanted, None
                if sid in self._calls:
                    continue  # a page builds it now; it takes that build
                self._busy = sid
                self._ready.clear()  # one prepared session at a time
            prep = None
            try:
                prep = self._build_noted(sid)
            except Exception:
                # remembered (_build_noted): take() raises it for the page to show, Next skips the session
                log.warning("%s: background preparation failed", sid, exc_info=True)
            with self._cv:
                self._busy = None
                if prep is not None and not self._closed:
                    self._ready = {sid: prep}
                self._cv.notify_all()

    def close(self, timeout: float = 120) -> None:
        with self._cv:
            self._closed = True
            self._ready.clear()
            self._cv.notify_all()
        self._thread.join(timeout)


# --- one browser tab ---

class _Page:
    """One browser tab: one session at a time; Next replaces the document's content in place."""

    def __init__(self, server, doc):
        self.server, self.doc = server, doc
        self.sid: str | None = None  # the session shown (or being opened)
        self.claim: str | None = None  # the session Next is opening
        self.created = time.monotonic()
        self.connected = False
        self.busy = False
        self.notes: list[str] = []  # side-file failures; kept when Next opens another session
        self.prepared = None
        self.version = 0  # of the window's working estimates (make_app's on_change)
        self.saved_version = None  # the version Save results saved last; None: not saved on this page
        self.next_button = self.next_text = self.notes_div = self.wave = None
        self.out_of_date = self.saved_before = None

    # -- state the server reads --
    def session(self):
        try:
            ctx = self.doc.session_context
        except Exception:
            return None
        return getattr(ctx, "session", None) if ctx is not None else None

    def holding(self) -> str | None:
        """How a browser shows this page: "connected" now, "loading" (never connected yet, for at most
        CONNECT_GRACE_S since it was asked for), or None (the tab left it)."""
        s = self.session()
        if s is not None and not s.destroyed and s.connection_count > 0:
            self.connected = True
            return "connected"
        if not self.connected and time.monotonic() - self.created < CONNECT_GRACE_S:
            return "loading"
        return None

    def is_open(self) -> bool:
        return self.holding() is not None

    # -- content --
    def show_message(self, text: str, title: str = INDEX_TITLE, holding: bool = False) -> None:
        """Only a text on the page. holding: the page still holds its session (it is being opened)."""
        if not holding:
            self.sid = None
        self.doc.clear()
        self.doc.title = title
        self.doc.add_root(Div(text=html.escape(text, quote=False), name="message"))

    def show_index(self) -> None:
        waiting = self.server.waiting()
        self.doc.clear()
        self.doc.title = INDEX_TITLE
        if not waiting:
            text = html.escape(NONE_WAITING)
        else:
            links = "".join(f'<li><a href="/?sid={quote(s, safe="")}">{html.escape(s)}</a></li>' for s in waiting)
            text = f"<b>{html.escape(INDEX_HEAD)}</b><ul>{links}</ul>"
        self.doc.add_root(Div(text=text, name="index"))

    def open(self, sid: str) -> None:
        """The page of a session requested by the browser (the document has no session yet: no lock needed)."""
        srv = self.server
        # the name comes from the address bar: a session name, never a path into another folder
        if not _SID_RE.fullmatch(sid) or not srv.paths.registry_file(sid).is_file():
            return self.show_message(UNKNOWN.format(sid=sid))
        if srv.claim_status(self, sid) != "claimed":
            # most often a reload: the browser asks for the new page while the old page is still connected; or
            # the other page was left while it loaded and will never connect
            self.show_message(OPENING.format(sid=sid), TITLE.format(sid=sid))
            self.doc.add_timeout_callback(partial(self._claim_again, sid), RETRY_OPEN_MS)
            return
        prep = srv.preparer.take_ready(sid)
        if prep is None:
            # Not prepared: the request is answered at once with "Opening" and the session is built off it
            # (seconds for a session of many components), as after a refused claim; the window replaces it.
            self.show_message(OPENING.format(sid=sid), TITLE.format(sid=sid), holding=True)
            self.doc.add_next_tick_callback(without_document_lock(partial(self._take, sid)))
            return
        self.show(sid, prep)

    def _claim_again(self, sid: str) -> None:
        """RETRY_OPEN_MS after a refused claim (under the document lock). A tab connected to the session now is
        another tab; a page that has not connected yet is waited for until it connects (then refused) or its
        CONNECT_GRACE_S is over (then the session is taken)."""
        status = self.server.claim_status(self, sid)
        if status == "connected":
            self.show_message(SECOND_TAB.format(sid=sid))
        elif status == "loading":
            self.doc.add_timeout_callback(partial(self._claim_again, sid), RETRY_OPEN_MS)
        else:
            self.doc.add_next_tick_callback(without_document_lock(partial(self._take, sid)))

    def _take(self, sid: str) -> None:
        """Without the document lock: the session may still be prepared."""
        prep = err = None
        try:
            prep = self.server.preparer.take(sid)
        except Exception as e:
            err = self.server.open_failure(sid, e)
        self._next_tick(self._taken, sid, prep, err)

    def _taken(self, sid: str, prep, err) -> None:
        if err is not None:
            # the text first, then the session is let go: whoever sees it free sees why
            self.show_message(err, holding=True)
            self.server.release(self)
            return
        try:
            self.show(sid, prep)
        except Exception as e:
            log.exception("%s: cannot open", sid)
            self.show_message(CANNOT_OPEN.format(sid=sid, what=page_error(e)))

    def show(self, sid: str, prep) -> None:
        """Replace the document's content with the window of the prepared session (under the document lock, or
        before the document has a session)."""
        srv = self.server
        saved_before, out_of_date = srv.session_notices(sid)
        self.doc.clear()
        self.sid, self.claim, self.busy, self.prepared = sid, None, False, prep
        self.version, self.saved_version = 0, None
        self.doc.title = TITLE.format(sid=sid)
        # the settings the session was prepared with: the config is read at each preparation
        kwargs = getattr(prep, "bkapp_kwargs", None) or srv.bkapp_kwargs
        wave_cfg = getattr(prep, "wave_cfg", None)
        hint = wave_hint(getattr(prep, "wave_frac", None), srv.wave_cfg if wave_cfg is None else wave_cfg)
        bm = _bm()
        editable = not bm._autoinspected(prep.estimates)
        self.doc.add_root(self._header(sid, hint, saved_before, out_of_date, editable=editable))

        def save(est):
            return srv.final_save(self, sid, prep.stamp, est, exports=0 in self.exports.active)

        app = bm.make_app(prep.fname, prep.options["default_fps"], kwargs, prepared=prep,
                             final_save=save,
                             progress_save=partial(srv.progress_save, sid),
                             refuse_autoinspected=AUTOINSPECTED.format(sid=sid), on_change=partial(self.changed, sid),
                             artifact_candidates=srv.artifact_candidates(sid, prep.stamp))
        app(self.doc)
        log.info("%s opened", sid)
        srv.after_open(self, sid)

    def _header(self, sid, hint: str | None = None, saved_before: str | None = None,
                out_of_date: str | None = None, *, editable=True):
        self.next_button = Button(label=NEXT_LABEL.format(sid=""), button_type="primary", visible=False,
                                  name="next", width_policy="fit")
        self.next_button.on_event("button_click", self._on_next)
        self.next_text = Div(text="", name="next_text", visible=False)
        self.out_of_date = Div(text=html.escape(out_of_date or "", quote=False), name="out_of_date",
                               visible=bool(out_of_date), styles=WAVE_STYLE)
        self.saved_before = Div(text=html.escape(saved_before or "", quote=False), name="saved_before",
                                visible=bool(saved_before), styles=WAVE_STYLE)
        self.wave = Div(text=html.escape(hint or "", quote=False), name="wave", visible=bool(hint),
                        styles=WAVE_STYLE)
        self.notes_div = Div(text=self._notes_html(), name="notes", visible=bool(self.notes))
        controls = []
        if editable:
            self.exports = CheckboxGroup(labels=["Exports"], active=[], name="inspection_exports")
            exclusion_buttons, exclusion_panel = self._exclusion_controls(sid)
            video_button, video = self._video_controls(sid)
            waves = self._wave_observation(sid)
            controls = [row(self.exports, waves, video_button, *exclusion_buttons), exclusion_panel, video]
        return column(row(Div(text=f"<b>{html.escape(sid)}</b>", name="session"), self.next_button,
                          self.next_text), *controls, self.out_of_date, self.saved_before, self.wave, self.notes_div,
                      name="inspection_header")

    def _wave_observation(self, sid):
        rec = registry.load_record(self.server.paths, sid)
        observed = any(a.code == "manual_calcium_waves" for a in rec.anomalies)
        box = CheckboxGroup(labels=["Calcium waves observed"], active=[0] if observed else [],
                            name="manual_calcium_waves")

        def record(attr, old, new):
            if self.sid != sid:
                return
            try:
                actions.set_manual_waves(self.server.paths, sid, 0 in new, actions.current_user())
            except (OSError, ValueError) as exc:
                box.remove_on_change("active", record)
                try:
                    box.active = old
                finally:
                    box.on_change("active", record)
                self.add_note(f"Could not save the wave observation: {exc}")

        box.on_change("active", record)
        return box

    def _video_controls(self, sid):
        from bearmind.estimates_viewer import _mc_preview
        from bearmind.video import write_mc_clip

        preview = _mc_preview(self.server.paths, sid)
        source = self.server.paths.mc_video(sid)
        has_source = source.is_file()
        available = preview is not None or has_source
        button = Button(label="Show MC video" if available else "MC video unavailable", disabled=not available)
        player = Div()
        seek = Button(label="Play from trace start", visible=has_source, width_policy="fit")
        panel = column(seek, player, visible=False)

        def show_video(path, autoplay=False):
            player.text = (f'<video controls {"autoplay " if autoplay else ""}preload="metadata" width="540" '
                           f'src="/mc-preview/{quote(path.name)}"></video>')
            if preview is not None and path != preview:
                player.text += f'<p><a href="/mc-preview/{quote(preview.name)}" target="_blank">Full MC preview</a></p>'

        def clip_ready(clip, future):
            seek.disabled = False
            try:
                future.result()
            except Exception:
                log.exception("%s: MC clip could not be prepared", sid)
                player.text = "Could not prepare the selected MC interval. Details in the series log."
            else:
                if panel.visible:
                    show_video(clip, autoplay=True)

        def play():
            trace = self.doc.get_model_by_name("inspection_trace")
            times = self.prepared.estimates.time
            start = trace.x_range.start if trace is not None else times[0]
            frame = min(int(np.searchsorted(times, start)), len(times) - 1)
            try:
                clip = self.server.paths.preview(sid, f"mc_clip_{source.stat().st_mtime_ns}_{frame}")
                clip.parent.mkdir(parents=True, exist_ok=True)
                future = self.server._bg.submit(write_mc_clip, source, clip, frame)
            except (OSError, RuntimeError):
                log.exception("%s: could not schedule MC clip", sid)
                player.text = "Could not open the MC video. Details in the series log."
                return
            seek.disabled = True
            player.text = "Preparing the MC video from the start of the visible trace..."
            future.add_done_callback(lambda job: self._next_tick(clip_ready, clip, job))

        def toggle():
            panel.visible = not panel.visible
            button.label = "Hide MC video" if panel.visible else "Show MC video"
            if not panel.visible:
                player.text = ""
            elif preview is not None:
                show_video(preview)
            elif not seek.disabled:
                play()

        if available:
            button.on_click(toggle)
        seek.on_click(play)
        return button, panel

    def _exclusion_controls(self, sid):
        by_session = Button(label="Exclude session", button_type="warning")
        by_mouse = Button(label="Exclude mouse", button_type="warning")
        preview = Div()
        note = TextInput(title="Reason (optional)")
        apply = Button(label="Confirm exclusion", button_type="danger")
        cancel = Button(label="Cancel")
        panel = column(preview, note, row(apply, cancel), visible=False)
        targets = []

        def explain(whole_mouse):
            rec = registry.load_record(self.server.paths, sid)
            targets[:] = ([r.sid for r in registry.all_records(self.server.paths) if r.mouse == rec.mouse]
                          if whole_mouse else [sid])
            preview.text = ("The batch will skip these sessions. Unsaved edits on this page will be discarded."
                            "<br>" + html.escape(", ".join(targets)))
            panel.visible = True

        def exclude():
            if self.sid != sid or not panel.visible or not targets:
                return
            try:
                actions.set_excluded(self.server.paths, targets, True, actions.current_user(), note.value)
            except (OSError, ValueError) as exc:
                preview.text = f"Could not record exclusion: {html.escape(str(exc))}"
                return
            self.server.release(self)
            self.prepared = None
            self.show_index()

        by_session.on_click(partial(explain, False))
        by_mouse.on_click(partial(explain, True))
        apply.on_click(exclude)
        cancel.on_click(lambda: setattr(panel, "visible", False))
        return (by_session, by_mouse), panel

    def _show_saved_text(self, sid: str) -> None:
        """The status line of a saved page names Next while Next is offered, else says the tab can be closed
        (under the document lock). Only the save's own text is replaced: a text written after it (Save progress,
        Changed since the last save) stays."""
        status = self.doc.select_one({"name": "status"})
        if status is None or self.next_button is None:
            return
        own = {html.escape(t.format(sid=sid), quote=False) for t in (SAVED, SAVED_NEXT)}
        if status.text not in own:
            return
        text = SAVED_NEXT if self.next_button.visible else SAVED
        status.text = html.escape(text.format(sid=sid), quote=False)

    def _notes_html(self) -> str:
        return "<br>".join(html.escape(n, quote=False) for n in self.notes)

    def add_note(self, text: str) -> None:
        """A line on the page (under the document lock: through add_next_tick_callback)."""
        self.notes.append(text)
        if self.notes_div is not None:
            self.notes_div.text = self._notes_html()
            self.notes_div.visible = True

    def add_note_once(self, text: str) -> None:
        if text not in self.notes:
            self.add_note(text)

    def _next_tick(self, fn, *args) -> None:
        """Run fn(*args) under the document lock; nothing if the tab is gone (the series log has what matters)."""
        try:
            self.doc.add_next_tick_callback(partial(fn, *args))
        except Exception:
            log.debug("page gone, not updated", exc_info=True)

    # -- changes and Save results --
    def changed(self, sid: str, version: int) -> str | None:
        """on_change of the window (its callback, under the document lock). After a save, a change hides Next,
        which would drop the change, until the next save; a change back to the saved state (Revert change)
        offers it again. Returns the status line's new text, or None."""
        self.version = version
        if self.sid != sid or self.saved_version is None:
            return None
        if version == self.saved_version:
            self.saved(sid)
            return SAVED.format(sid=sid)
        self.next_button.visible = False
        self.next_text.visible = False
        return CHANGED_SINCE_SAVE

    def _saved_now(self) -> bool:
        return self.saved_version is not None and self.version == self.saved_version

    def saved(self, sid: str) -> None:
        """Save results of sid succeeded (in its callback, under the document lock): what the window shows is
        what was saved; offer the next session."""
        self.saved_version = self.version
        if self.saved_before is not None:
            self.saved_before.visible = False  # this page's save replaced that result
        if self.next_button is not None:
            self.next_button.visible = False
        if self.next_text is not None:
            self.next_text.visible = False
        self.server.background(self._find_next, sid)

    def _pick_next(self, current: str | None):
        """(the session Next offers after current, notes on waiting sessions skipped because they cannot be
        opened, the text when there is none). Skipped are those whose last preparation failed with nothing
        changed since (Preparer.failed)."""
        srv = self.server
        order, held = srv.next_order(current, self)
        notes = []
        for s in order:
            e = srv.preparer.failed(s)
            if e is None:
                return s, notes, None
            notes.append(SKIPPED.format(text=srv.open_failure(s, e, logged=False)))
        if held:
            text = (OPEN_ELSEWHERE if len(held) == 1 else OPEN_ELSEWHERE_MANY).format(sids=", ".join(held))
        else:
            text = NONE_OPENABLE if notes else NO_MORE
        return None, notes, text

    def _find_next(self, sid: str) -> None:
        nxt, notes, text = self._pick_next(sid)
        if nxt is not None:
            self.server.preparer.prepare(nxt)
        self._next_tick(self._offer_next, sid, nxt, notes, text)

    def _offer_next(self, sid: str, nxt: str | None, notes=(), text: str | None = None) -> None:
        for n in notes:
            self.add_note_once(n)
        if self.sid != sid or self.busy or not self._saved_now():
            return  # the page has moved on, or changed since the save
        if nxt is None:
            self.next_button.visible = False
            self.next_text.text = html.escape(text or NO_MORE)
            self.next_text.visible = True
        else:
            self.next_button.label = NEXT_LABEL.format(sid=nxt)
            self.next_button.disabled = False
            self.next_button.visible = True
            self.next_text.visible = False
        self._show_saved_text(sid)

    def side_files_done(self, sid: str, future) -> None:
        """Done callback of the side-file writer (its thread): a failure goes on the page through the document's
        next tick, never from this thread; the writer has logged it with its traceback."""
        e = None if future.cancelled() else future.exception()
        if e is not None:
            self._next_tick(self.add_note, SIDE_FILES_FAILED.format(sid=sid, what=page_error(e)))

    # -- Next --
    def _on_next(self, event) -> None:
        if self.busy:
            return
        self.busy = True
        self.next_button.disabled = True
        self.doc.add_next_tick_callback(without_document_lock(self._next_work))

    def _next_work(self) -> None:
        """Without the document lock: the next session may still be prepared; the page stays responsive. A
        session that cannot be opened is skipped with a note, and the one after it is offered, not opened."""
        srv, current = self.server, self.sid
        nxt = prep = err = offer = text = None
        notes = []
        try:
            # the waiting list now, not when the button was offered: a session decided meanwhile is skipped
            nxt, notes, text = self._pick_next(current)
            if nxt is not None:
                if srv.claim(self, nxt, next_=True):
                    try:
                        prep = srv.preparer.take(nxt)
                    except Exception as e:
                        srv.release_claim(self)
                        notes.append(SKIPPED.format(text=srv.open_failure(nxt, e)))
                        # its failure is remembered now: the order after it skips it
                        offer, more, text = self._pick_next(nxt)
                        notes += more
                        nxt = None
                else:
                    err = SECOND_TAB.format(sid=nxt)
        except Exception as e:
            srv.release_claim(self)
            err = srv.open_failure(nxt, e) if nxt else CANNOT_OPEN.format(sid=current, what=page_error(e))
        if offer is not None:
            srv.preparer.prepare(offer)
        self._next_tick(self._next_done, current, nxt, prep, err, notes, offer, text)

    def _next_done(self, current, nxt, prep, err, notes=(), offer=None, text=None) -> None:
        self.busy = False
        for n in notes:
            self.add_note_once(n)
        if self.sid != current:
            self.server.release_claim(self)
            return
        if err is not None or nxt is None:
            self.server.release_claim(self)
            self.next_button.disabled = False
            if offer is not None:
                self.next_button.label = NEXT_LABEL.format(sid=offer)
                self.next_button.visible = True
                self.next_text.visible = False
            else:
                self.next_button.visible = nxt is not None
                self.next_text.text = html.escape(err if err is not None else (text or NO_MORE))
                self.next_text.visible = True
            self._show_saved_text(current)
            return
        if not self._saved_now():
            # edited while the next session loaded: Next would drop the edit. The page stays as it is (the status
            # says to save again, changed() hid Next), and the session goes back to the Preparer for the Next
            # after that save.
            self.server.release_claim(self)
            self.server.preparer.give_back(nxt, prep)
            return
        try:
            self.show(nxt, prep)
        except Exception as e:
            log.exception("%s: cannot open", nxt)
            self.server.release_claim(self)
            self.show_message(CANNOT_OPEN.format(sid=nxt, what=page_error(e)))


# --- the server ---

class InspectServer:
    """serve() of one series; tests keep the object to stop it and to reach its pages."""

    def __init__(self, series_root, sid: str | None = None, port: int | None = None, open_browser: bool = True,
                 idle_exit_s: float | None = None, quiet_busy: bool = False):
        self.paths = SeriesPaths(Path(series_root).resolve())
        self.sid, self.port, self.open_browser, self.idle_exit_s = sid, port, open_browser, idle_exit_s
        self.quiet_busy = quiet_busy  # code 3 without its console line: the inspect command reuses that server
        self.url: str | None = None
        self.started = threading.Event()
        self.stopped = threading.Event()
        self._stop_requested = threading.Event()
        self._lock = threading.RLock()
        self._pages: dict = {}
        self._side_futures: set = set()  # side-file jobs not done yet (a stopping server waits for them)
        self._side_last: dict = {}  # sid -> its last job not done yet
        self._side_saves: dict = {}  # side-file job not done yet -> (sid, the time of its save)
        self._cfg = None
        self._io_loop = None
        self._lock_fh = None
        self._lock_info: dict = {}
        self._lock_len = 0
        self._last_open = time.monotonic()
        self.preparer: Preparer | None = None
        self._bg: ThreadPoolExecutor | None = None

    # -- config --
    @property
    def cfg(self) -> dict:
        if self._cfg is None:
            self._cfg = config.resolve(self.paths)["inspection"]
        return self._cfg

    def read_cfg(self) -> dict:
        """The series' inspection settings read again (each preparation does it: a new warn_frac or trace_points
        needs no restart); the settings read last when the config cannot be read now, which the log says."""
        try:
            cfg = config.resolve(self.paths)["inspection"]
        except Exception:
            if self._cfg is None:
                raise
            log.warning("the series config cannot be read now: the inspection settings read before are used",
                        exc_info=True)
            return self._cfg
        self._cfg = cfg
        return cfg

    @staticmethod
    def _kwargs_of(c: dict) -> dict:
        return {"mode": "legacy", "end_frame": None, "enable_gpu_backend": bool(c.get("webgl", True)),
                "trace_points": int(c.get("trace_points", 2000))}

    @property
    def bkapp_kwargs(self) -> dict:
        return self._kwargs_of(self.cfg)

    @property
    def wave_cfg(self) -> dict:
        return self.cfg.get("wave") or {}

    # -- sessions --
    def stamp(self, sid: str) -> _Stamp:
        return _stamp_of(self.paths, registry.load_record(self.paths, sid))

    def _preparation_stamp(self, sid):
        rec = registry.load_record(self.paths, sid)
        full = _estimates_file(self.paths, rec)
        source = light_estimates.inspection_input(self.paths, sid, full)
        return _stamp_of(self.paths, rec), source, runner._file_stat(source)

    def failure_key(self, sid: str):
        """What a failed preparation of sid depends on (Preparer): its stamp, its record (a rescan rewrites it)
        and its timestamps files."""
        rec = registry.load_record(self.paths, sid)
        files = [self.paths.registry_file(sid)] + [self.paths.root / p.timestamps_file for p in rec.parts
                                                   if p.timestamps_file]
        full = _estimates_file(self.paths, rec)
        files.append(light_estimates.light_path(full))
        return _stamp_of(self.paths, rec), [runner._file_stat(f) for f in files]

    def build(self, sid: str):
        """The PreparedSession of sid, with .sid and .stamp (taken before the file is read: a CNMF-E that writes
        new estimates meanwhile makes a later save refuse), and the inspection settings it was built with
        (.bkapp_kwargs, .wave_cfg: read again for each preparation)."""
        paths = self.paths
        rec = registry.load_record(paths, sid)
        cnmf = rec.stages.get("cnmf")
        if cnmf is None or cnmf.state is not State.DONE:
            raise _NotDone(sid)
        stamp = _stamp_of(paths, rec)
        full = _estimates_file(paths, rec)
        fname = light_estimates.inspection_input(paths, sid, full)
        source_stat = runner._file_stat(fname)
        light = fname != full
        cfg = self.read_cfg()
        kwargs, wave_cfg = self._kwargs_of(cfg), cfg.get("wave") or {}
        wkey = self._wave_key(wave_cfg)
        try:
            time_s = session_time_s(paths, rec)
            contours, cached_frac = (None, None) if light else self._read_cache(sid, stamp, kwargs, wkey)
            bm = _bm()
            # forward slashes: the window titles its image with the part of the path after the last "/"
            prep = bm.prepare_session(fname.as_posix(), time=time_s, default_fps=DEFAULT_FPS, bkapp_kwargs=kwargs,
                                      contours=contours, threads=PREPARE_THREADS)
        except ValueError as e:
            m = _SHORT_RE.search(str(e))
            if m:
                raise _ShortTimestamps(sid, int(m.group(1)), int(m.group(2))) from e
            m = _PART_RE.search(str(e))
            if m:
                raise _PartTimestamps(sid, int(m.group(1)), int(m.group(2))) from e
            raise
        frac = cached_frac if cached_frac is not None else self._wave_frac(sid, prep.estimates, wave_cfg)
        if not light and prep.contours is not None and (contours is None or (cached_frac is None and frac is not None)):
            self._write_cache(sid, stamp, kwargs, prep.contours, frac, wkey)
        if frac is not None:
            # in the series log even without a threshold: the values a later warn_frac can be chosen from
            log.info("%s: calcium-wave share %.4f%s (inspection.wave.warn_frac %s)", sid, frac,
                     " (cached)" if cached_frac is not None else "", wave_cfg.get("warn_frac"))
        prep.sid, prep.stamp, prep.wave_frac = sid, stamp, frac
        prep.source_key = stamp, fname, source_stat
        prep.bkapp_kwargs, prep.wave_cfg = kwargs, wave_cfg
        return prep

    def artifact_candidates(self, sid, opened):
        entries = artifact_hints.load(self.paths)
        if sid in entries:
            rec = registry.load_record(self.paths, sid)
            if _stamp_of(self.paths, rec) == opened:
                return artifact_hints.for_record(entries, rec)
        return None

    def _wave_frac(self, sid: str, est, w: dict) -> float | None:
        """The session's share of wave frames (bearmind.wave) over the components the window lists, with each
        component's noise as the floor. Computed here, with the preparation and off the IOLoop (0.6 s at most on
        the May 2026 corpus); kept in the inspect cache. None when it cannot be computed: the hint is advice, and
        the session opens without it; also with fewer than wave.MIN_COMPONENTS kept components."""
        try:
            idx = est.idx_components
            if np.size(idx) < wave.MIN_COMPONENTS:
                log.info("%s: too few components for the wave hint (%d kept, at least %d needed)", sid,
                         np.size(idx), wave.MIN_COMPONENTS)
                return None
            return wave.wave_frac(est.C, idx, k_mad=float(w.get("k_mad", 3.0)),
                                  active_frac=float(w.get("active_frac", 0.3)), sn=wave.component_noise(est, idx))
        except Exception:
            log.warning("%s: calcium-wave share not computed", sid, exc_info=True)
            return None

    @staticmethod
    def _wave_key(w: dict) -> tuple | None:
        """What a cached wave share must match besides the estimates file: the rule's version and parameters."""
        try:
            return float(wave.RULE_VERSION), float(w.get("k_mad", 3.0)), float(w.get("active_frac", 0.3))
        except (TypeError, ValueError):
            return None  # not a number: _wave_frac fails and logs it

    def _read_cache(self, sid, stamp, kwargs, wkey):
        """(contours, wave share) of an earlier preparation of the same estimates file (size, mtime): the contours
        when cthr is the same, the share when its key (_wave_key) is the same; None for each that does not."""
        f = self.paths.inspection_cache(sid)
        if stamp.size is None or not f.is_file():
            return None, None
        contours = frac = None
        try:
            # the file is opened here, not by np.load: np.load leaves it open when the archive is broken, and on
            # Windows the new cache could then not replace it
            with open(f, "rb") as fh, np.load(fh, allow_pickle=False) as z:
                if (int(z["size"]), int(z["mtime_ns"])) != (stamp.size, stamp.mtime_ns):
                    return None, None
                if float(z["cthr"]) == float(kwargs.get("cthr", 0.3)):
                    coords, lengths = z["coords"], z["lengths"]
                    contours = list(np.split(coords, np.cumsum(lengths)[:-1])) if len(lengths) else []
                # a cache written before the share was kept has no wave_key
                if wkey is not None and "wave_key" in z.files and tuple(z["wave_key"].tolist()) == wkey:
                    frac = float(z["wave_frac"])
        except Exception:
            log.warning("%s: inspect cache not readable, computed again", sid, exc_info=True)
            return None, None
        return contours, frac

    def _write_cache(self, sid, stamp, kwargs, contours, frac, wkey) -> None:
        f = self.paths.inspection_cache(sid)
        tmp = f.with_name(f.name + ".partial")
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            lengths = np.array([len(c) for c in contours], dtype=np.int64)
            coords = (np.concatenate([np.asarray(c, dtype=np.float64) for c in contours])
                      if contours else np.zeros((0, 2)))
            extra = ({"wave_key": np.array(wkey, dtype=np.float64), "wave_frac": np.float64(frac)}
                     if frac is not None and wkey is not None else {})
            with open(tmp, "wb") as fh:
                np.savez(fh, size=np.int64(stamp.size), mtime_ns=np.int64(stamp.mtime_ns),
                         cthr=np.float64(kwargs.get("cthr", 0.3)), coords=coords, lengths=lengths, **extra)
            os.replace(tmp, f)
        except Exception:
            # only a cache: the next preparation computes the contours and the share again
            log.warning("%s: inspect cache not written", sid, exc_info=True)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def open_failure(self, sid: str, e: BaseException, logged: bool = True) -> str:
        """The page's text for a session that cannot be opened; logged: the error goes to the series log too."""
        if isinstance(e, _NotDone):
            return NOT_DONE.format(sid=sid)
        if logged:
            log.error("%s cannot be opened: %s", sid, e, exc_info=e)
        if isinstance(e, _ShortTimestamps):
            return SHORT_TIMESTAMPS.format(sid=sid, n_ts=e.n_ts, n_frames=e.n_frames)
        if isinstance(e, _PartTimestamps):
            return PART_TIMESTAMPS.format(sid=sid, n_frames=e.n_frames, n_rows=e.n_rows)
        return CANNOT_OPEN.format(sid=sid, what=page_error(e))

    def session_notices(self, sid: str) -> tuple[str | None, str | None]:
        """(the notice of a saved result, the notice of an out-of-date CNMF-E) for the header of sid's page;
        None for one that does not apply. Never raises: a notice that cannot be checked is left out, and the
        series log says why."""
        saved = out = None
        try:
            rec = registry.load_record(self.paths, sid)
        except Exception:
            log.warning("%s: page notices not checked, record not read", sid, exc_info=True)
            return None, None
        try:
            d = actions.counted_gate_decision(self.paths, rec)
            if d is not None and d.value == "cleaned" and self.paths.manual_result(sid).is_file():
                saved = SAVED_BEFORE.format(sid=sid, when=_when(d.when), who=d.who)
        except Exception:
            log.warning("%s: saved result not checked", sid, exc_info=True)
        try:
            out = self.schedule_notice(runner.StageView(self.paths), rec)
        except Exception:
            log.warning("%s: CNMF-E currency not checked", sid, exc_info=True)
        return saved, out

    def schedule_notice(self, view, rec) -> str | None:
        """Why a result saved for rec now would not count, or None: the batch cannot schedule the session (a
        config it cannot read, no frame rate), or it recomputes CNMF-E first."""
        problem = view.problem(rec)
        if problem is not None:
            return NOT_SCHEDULABLE.format(sid=rec.sid, problem=self._page_problem(problem))
        if not view.current_through(rec, "cnmf"):
            return CNMF_OUT_OF_DATE.format(sid=rec.sid)
        return None

    def _page_problem(self, problem: str) -> str:
        """A scheduling problem as a page names it: files of the series by their place in it (the series folder
        may have any letters), on one line, at most PROBLEM_MAX characters."""
        text = " ".join(str(problem).split())
        root = str(self.paths.root)
        for r in (root, root.replace("\\", "/")):
            text = text.replace(r + os.sep, "").replace(r + "/", "").replace(r, "")
        text = text.rstrip(" .")
        return text if len(text) <= PROBLEM_MAX else text[:PROBLEM_MAX - 3] + "..."

    def waiting(self) -> list[str]:
        """Sessions waiting for manual inspection whose CNMF-E is up to date, in Monitor's order (mouse, then
        session): a result saved on a CNMF-E the batch recomputes would not count."""
        view = runner.StageView(self.paths)
        sids = [r.sid for r in registry.all_records(self.paths)
                if actions.gate_waits(self.paths, r) and view.current_through(r, "cnmf")]
        return sorted(sids, key=lambda s: (naming.mouse_id(s), s))

    def next_order(self, after: str | None, page=None) -> tuple[list[str], list[str]]:
        """(the waiting sessions Next may offer, those after `after` in Monitor's order first, then from the
        start; not `after` and not one another open tab holds), (the waiting sessions other tabs hold)."""
        with self._lock:
            held = {s for p in self._pages.values() if p is not page and p.is_open() for s in (p.sid, p.claim) if s}
        waiting = [s for s in self.waiting() if s != after]
        order = [s for s in waiting if s not in held]
        if after is not None:
            key = (naming.mouse_id(after), after)
            later = [s for s in order if (naming.mouse_id(s), s) > key]
            order = later + [s for s in order if s not in later]
        return order, [s for s in waiting if s in held]

    def next_waiting(self, after: str | None, page=None) -> str | None:
        """The first waiting session after `after` in Monitor's order (from the start when none is after it),
        not `after` itself and not one another tab holds."""
        order, _ = self.next_order(after, page)
        return order[0] if order else None

    # -- tabs --
    def claim_status(self, page, sid: str, next_: bool = False) -> str:
        """page holds sid ("claimed") unless another page does: "connected" when one of them is connected,
        "loading" when they have only not connected yet (Page.holding). The check and the claim are one step."""
        with self._lock:
            loading = False
            for p in self._pages.values():
                if p is page or sid not in (p.sid, p.claim):
                    continue
                state = p.holding()
                if state == "connected":
                    return "connected"
                loading = loading or state == "loading"
            if loading:
                return "loading"
            if next_:
                page.claim = sid
            else:
                page.sid = sid
            return "claimed"

    def claim(self, page, sid: str, next_: bool = False) -> bool:
        """page holds sid unless another open tab does (False then)."""
        return self.claim_status(page, sid, next_) == "claimed"

    def release(self, page) -> None:
        with self._lock:
            page.sid = None

    def release_claim(self, page) -> None:
        with self._lock:
            page.claim = None

    def pages(self) -> list:
        with self._lock:
            return list(self._pages.values())

    def page_of(self, session_id: str):
        with self._lock:
            return self._pages.get(session_id)

    def _make_doc(self, doc) -> None:
        """A browser asked for a page. Bokeh builds documents in a worker thread, so a slow preparation does not
        hold up the other tabs. Never a dead page: every failure becomes a message."""
        page = _Page(self, doc)
        doc.template = _page_template()
        ctx = doc.session_context
        key = ctx.id if ctx is not None else str(id(page))
        with self._lock:
            self._pages[key] = page

        def destroyed(session_context):
            with self._lock:
                self._pages.pop(session_context.id, None)
        doc.on_session_destroyed(destroyed)
        try:
            sid = _sid_argument(doc)
            if not sid:
                page.show_index()
            else:
                page.open(sid)
        except Exception as e:
            log.exception("page not built")
            try:
                page.show_message(CANNOT_OPEN.format(sid=_sid_argument(doc) or "the page", what=page_error(e)))
            except Exception:
                log.exception("message page not built")

    def after_open(self, page, sid: str) -> None:
        self.background(lambda: self._prepare_after(page, sid))

    def _prepare_after(self, page, sid):
        # The Preparer holds one prepared session (an hour of many components is GBs): with two tabs at work,
        # the session opened last has its next one prepared, and the other tab's Next builds its own on the click.
        order, _ = self.next_order(sid, page)
        nxt = next((s for s in order if self.preparer.failed(s) is None), None)
        if nxt is not None:
            self.preparer.prepare(nxt)

    def background(self, fn, *args) -> None:
        """Small jobs off the pages' threads (the waiting list reads every registry file)."""
        bg = self._bg
        if bg is None:
            return
        try:
            bg.submit(self._logged, fn, *args)
        except RuntimeError:
            pass  # stopping

    @staticmethod
    def _logged(fn, *args):
        try:
            fn(*args)
        except Exception:
            log.exception("background job failed")

    # -- saves --
    def final_save(self, page, sid: str, opened: _Stamp, est, *, exports=False) -> str:
        """Save results: the result, then the decision "cleaned"; side files in the background. Never raises:
        the page shows the returned text."""
        try:
            rec = registry.load_record(self.paths, sid)
            now = _stamp_of(self.paths, rec)
            notice = self.schedule_notice(runner.StageView(self.paths), rec) if now == opened else None
        except Exception as e:
            log.exception("%s: save not checked, registry not read", sid)
            return SAVE_FAILED.format(what=page_error(e))
        if now != opened:
            log.warning("%s: result not saved, CNMF-E changed after the session was opened (%s -> %s)",
                        sid, opened, now)
            _say(f"[WARN] {sid}: result not saved; CNMF-E changed after the session was opened")
            return outdated_text(now)
        if notice is not None:
            # the gate would take the result, but the batch recomputes CNMF-E first and drops it, or cannot run
            log.warning("%s: result not saved: %s", sid, notice)
            _say(f"[WARN] {sid}: result not saved; CNMF-E is out of date or the session cannot be scheduled")
            return notice
        bm = _bm()
        try:
            light_estimates.remember_input(self.paths, sid, est)
            bm.write_result(est, self.paths.manual_result(sid))
        except Exception as e:
            log.exception("%s: save failed", sid)
            return SAVE_FAILED.format(what=page_error(e))
        # the result is on disk, but without the decision the batch does not take it: the person saves again
        try:
            res = actions.gate_cleaned(self.paths, sid, actions.current_user())
        except Exception as e:
            log.exception("%s: result written, decision not recorded", sid)
            return DECISION_FAILED.format(what=page_error(e))
        if sid in res.failed:
            code, detail = res.failed[sid]
            log.error("%s: result written, decision not recorded: %s %s", sid, code, detail)
            return DECISION_FAILED.format(what=code)
        log.info("%s: manual result saved, decision cleaned recorded", sid)
        _say(f"[OK] {sid}: result saved, decision cleaned recorded")
        if exports:
            self._queue_side_files(page, sid, est)
        page.saved(sid)
        return SAVED.format(sid=sid)

    def _queue_side_files(self, page, sid: str, est) -> None:
        """The side files of this save after those already being written. A queued job of an earlier save of the
        session is dropped: only the last save's files are kept, and each job holds the large arrays."""
        bm = _bm()
        with self._lock:
            earlier = self._side_last.get(sid)
            full = self.paths.manual_result(sid)
            snap = full.with_name(f".{sid}-export-{uuid4().hex}.pickle")
            try:
                # Pin this save so a newer save with Exports off cannot change the child process's input.
                try:
                    os.link(full, snap)
                    source = snap
                except OSError:
                    source = None  # a filesystem without hard links: the writer owns the in-memory result
                future = bm.write_side_files_in_background(est, self.paths.inspection_dir(sid), f"{sid}_",
                                                           source=source)
            except Exception as e:  # the executor is shut down: the result and the decision stand
                snap.unlink(missing_ok=True)
                log.exception("%s: side files not queued", sid)
                page.add_note(SIDE_FILES_FAILED.format(sid=sid, what=page_error(e)))
                return  # the earlier save's job stays: its files are the newest that will be written
            self._side_futures.add(future)
            self._side_last[sid] = future
            self._side_saves[future] = (sid, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            if earlier is not None and earlier.cancel():
                log.info("%s: side files of an earlier save dropped, this save replaces them", sid)
        # the page through a weak reference: a finished Future keeps its callbacks, and a closed tab's page holds
        # its document and the session's data
        future.add_done_callback(partial(self._side_files_done, weakref.ref(page), sid, snap))

    def _side_files_done(self, page_ref, sid: str, snap: Path, future) -> None:
        """Done callback (the writer's thread, or here when cancelled): forget the job; a failure goes on the
        page if the tab is still there."""
        try:
            snap.unlink(missing_ok=True)
        except OSError:
            log.warning("Could not remove the export input snapshot: %s", snap, exc_info=True)
        with self._lock:
            self._side_futures.discard(future)
            self._side_saves.pop(future, None)
            if self._side_last.get(sid) is future:
                del self._side_last[sid]
        page = page_ref()
        if page is not None:
            page.side_files_done(sid, future)

    def progress_save(self, sid: str, est) -> str:
        """Save progress: a copy in 5_Inspection/<SID>/progress, the date in its name; no decision."""
        name = f"{sid}_{datetime.now():%Y-%m-%d_%H-%M-%S}_estimates.pickle"
        try:
            light_estimates.remember_input(self.paths, sid, est)
            _bm().write_result(est, self.paths.inspection_progress_dir(sid) / name)
        except Exception as e:
            log.exception("%s: progress not saved", sid)
            return SAVE_FAILED.format(what=page_error(e))
        log.info("%s: progress saved: %s", sid, name)
        return PROGRESS_SAVED.format(name=name)

    # -- running --
    def request_stop(self) -> None:
        """Stop the server from any thread."""
        self._stop_requested.set()
        loop = self._io_loop
        if loop is not None:
            loop.add_callback(loop.stop)

    def run(self) -> int:
        """0 normal exit; 2 bad input; 3 already running."""
        try:
            fh = runner._take_lock(self.paths.inspection_lock, {"url": None, "current": [], "prepared": None})
            if fh is None:
                if not self.quiet_busy:
                    _say(ALREADY_RUNNING.format(url=wait_url(self.paths) or "address unknown"))
                return BUSY
            self._lock_fh = fh
            self._lock_len = fh.tell()
            me = psutil.Process()
            self._lock_info = {"pid": me.pid, "create_time": me.create_time(),
                               "time": datetime.now().isoformat(timespec="seconds"), "url": None, "current": [],
                               "prepared": None}
            try:
                code = self._check_start()
                if code:
                    return code
                return self._serve()
            finally:
                # On Windows the file cannot be deleted while a reader has it open, and it would stay with this
                # (live) process in it: "no holder" first, so nobody waits for it
                self._rewrite_lock(pid=None, create_time=None, url=None, stopping=False, current=[], prepared=None)
                self._lock_fh = None
                runner._drop_lock(self.paths.inspection_lock, fh)
        finally:
            self.stopped.set()

    def _check_start(self) -> int:
        try:
            self.cfg  # noqa: B018  a broken series config is named before anything listens
        except Exception as e:
            _say(f"[FAILED] the series config cannot be read: {actions.config_problem(self.paths, e)}")
            return BAD_INPUT
        if self.sid is None:
            return OK
        try:
            rec = registry.load_record(self.paths, self.sid)
        except FileNotFoundError:
            _say(f"[FAILED] unknown session {self.sid}")
            return BAD_INPUT
        cnmf = rec.stages.get("cnmf")
        if cnmf is None or cnmf.state is not State.DONE:
            _say(NOT_DONE_CONSOLE.format(sid=self.sid))
            return BAD_INPUT
        return OK

    def _listen(self, io_loop) -> Server:
        """Server on localhost; port 0 takes a free one. The websocket origins name the port, so a free port is
        found first (and found again if another program takes it before the server binds it)."""
        want = int(self.cfg.get("port", 0) if self.port is None else self.port)
        for attempt in range(5):
            port = want or _free_port()
            try:
                return Server({"/": self._make_doc}, io_loop=io_loop, port=port, address="localhost",
                              allow_websocket_origin=[f"localhost:{port}", f"127.0.0.1:{port}"],
                              check_unused_sessions_milliseconds=CHECK_UNUSED_MS,
                              unused_session_lifetime_milliseconds=UNUSED_SESSION_MS,
                              # passed on to Tornado's Application: every response goes through them
                              transforms=[_NoStorePages],
                              extra_patterns=[(r"/mc-preview/([A-Za-z0-9_-]+_mc(?:_clip_\d+_\d+)?\.mp4)", StaticFileHandler,
                                               {"path": str(self.paths.root / "Preview")})])
            except OSError as e:
                if want or attempt == 4:
                    raise OSError(f"cannot listen on port {port}") from e
        raise AssertionError("unreachable")

    def _serve(self) -> int:
        handler = _attach_series_log(self.paths)
        level = log.level
        log.setLevel(logging.INFO)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        io_loop = IOLoop.current()
        server = tick = None
        self.preparer = Preparer(self.build, self._preparation_stamp, self.failure_key)
        self._bg = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bearmind-inspect-bg")
        try:
            try:
                server = self._listen(io_loop)
            except OSError as e:
                # the port is in use (or not allowed): the cause's text is the system's, in its language
                _say(f"[FAILED] {e}: {type(e.__cause__).__name__}; give another port with --port")
                log.error("cannot listen", exc_info=True)
                return BAD_INPUT
            self.url = f"http://localhost:{server.port}"
            self._rewrite_lock(url=self.url)
            server.start()
            idle = self.cfg.get("idle_exit_s", 600) if self.idle_exit_s is None else self.idle_exit_s
            self._idle_s = float(idle)
            self._last_open = time.monotonic()
            tick = PeriodicCallback(self._tick, TICK_MS)
            tick.start()
            if self.sid:
                self.preparer.prepare(self.sid)
            else:
                self.background(_bm)  # CaImAn and driada load while the browser shows the list of sessions
            log.info("inspection server started: %s", self.url)
            _say(STARTED.format(url=self.url))
            if self.open_browser:
                webbrowser.open(session_url(self.url, self.sid) if self.sid else self.url + "/")
            self._io_loop = io_loop
            self.started.set()
            if not self._stop_requested.is_set():
                io_loop.start()
            return OK
        finally:
            self._io_loop = None
            if tick is not None:
                tick.stop()
            # no address any more, but the lock stays until the side files are written: the inspect command waits
            # for this server to end instead of opening an address that no longer answers
            self._rewrite_lock(url=None, stopping=True, current=[], prepared=None)
            if server is not None:
                server.stop()
            loop.run_until_complete(loop.shutdown_default_executor())
            self._bg.shutdown(wait=True)
            self.preparer.close()
            with self._lock:
                pending = list(self._side_futures)
                self._pages.clear()
            # the side files of the last saves are finished before the lock goes: a new server of the series
            # must not write the same files at the same time
            self._wait_side_files(pending)
            io_loop.close()
            asyncio.set_event_loop(None)
            log.info("inspection server stopped")
            log.setLevel(level)
            _detach_series_log(handler)

    def _wait_side_files(self, pending) -> None:
        """Until the side-file jobs are done, a line in the series log every SIDE_FILES_LOG_S; past
        SIDE_FILES_CAP_S the writers are stopped, and the folder of each session whose files were not all
        written gets a file that says so (side_files.incomplete_marker); a complete write later removes it."""
        t0 = time.monotonic()
        while True:
            left = [f for f in pending if not f.done()]
            if not left:
                return
            waited = time.monotonic() - t0
            if waited >= SIDE_FILES_CAP_S:
                with self._lock:
                    saves = [self._side_saves.get(f) for f in left]
                incomplete = {}  # sid -> the latest save whose files were not written
                for sid, when in sorted((x for x in saves if x is not None), key=lambda x: x[1]):
                    incomplete[sid] = when
                bm = _bm()
                for f in left:
                    f.cancel()  # a job that has not started yet must not start a writer after this
                stopped = bm.stop_side_files()
                log.warning("side files of %d saves not written after %.0f s: stopped (%d writer processes)",
                            len(left), waited, stopped)
                _say(f"[WARN] side files of {len(left)} saves not written after {waited:.0f} s; stopped")
                try:
                    wait_futures(left, timeout=60)  # their jobs end once the processes are gone
                finally:
                    bm.resume_side_files()
                for sid, when in incomplete.items():
                    self._mark_incomplete(sid, when)
                return
            log.info("stopping: waiting for the side files of %d saves (%.0f s so far)", len(left), waited)
            wait_futures(left, timeout=min(SIDE_FILES_LOG_S, SIDE_FILES_CAP_S - waited))

    def _mark_incomplete(self, sid: str, when: str) -> None:
        from bearmind import side_files  # pandas, scipy, tifffile: only for this, at a stop past the cap
        f = side_files.incomplete_marker(self.paths.inspection_dir(sid), f"{sid}_")
        text = (f"The side files of {sid} in this folder are incomplete: the inspection server stopped writing "
                f"those of the save of {when} after {SIDE_FILES_CAP_S / 60:g} min (traces.csv, filters, "
                f"filters_session.mat may be missing, or be those of an earlier save). The saved result and its "
                f"decision are not affected. Save results again in the inspection window to write them.\n")
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text, encoding="utf-8")
        except OSError:
            log.warning("%s: %s not written", sid, f.name, exc_info=True)

    def _tick(self) -> None:
        """Every TICK_MS on the IOLoop: idle exit, and the open sessions and the prepared one in the lock."""
        if self._stop_requested.is_set():
            self._io_loop.stop()
            return
        now = time.monotonic()
        with self._lock:
            open_pages = [p for p in self._pages.values() if p.is_open()]
        if open_pages:
            self._last_open = now
        elif now - self._last_open >= self._idle_s:
            log.info("no open browser tab for %.0f s: stopping", self._idle_s)
            _say(f"[OK] inspection server stopped: no open browser tab for {self._idle_s:g} s")
            self._io_loop.stop()
            return
        current = sorted({p.sid for p in open_pages if p.sid})
        prepared = self.preparer.prepared if self.preparer is not None else None
        if current != self._lock_info.get("current") or prepared != self._lock_info.get("prepared"):
            self._rewrite_lock(current=current, prepared=prepared)

    def _rewrite_lock(self, **fields) -> None:
        """New text in the held lock file, in place: the OS lock stays (it covers a byte past the text). A shorter
        text is padded with spaces, so a reader never finds the end of a longer old one after it."""
        fh = self._lock_fh
        if fh is None:
            return
        self._lock_info.update(fields)
        data = json.dumps(self._lock_info).encode("utf-8")
        try:
            fh.seek(0)
            fh.write(data + b" " * max(0, self._lock_len - len(data)))
            self._lock_len = max(self._lock_len, len(data))
        except OSError:
            log.warning("inspection lock not updated", exc_info=True)


class _NoStorePages(OutputTransform):
    """Cache-Control: no-store on the HTML pages. A page kept in the browser's back-forward cache keeps its
    websocket, and with it its session, open after the tab has left it: the session would stay held (a second
    tab refused, Next skipping it) and the server would never be idle."""

    def transform_first_chunk(self, status_code, headers, chunk, finishing):
        if headers.get("Content-Type", "").startswith("text/html"):
            headers["Cache-Control"] = "no-store"
        return status_code, headers, chunk


# Before BokehJS, which opens the websocket: a browser that keeps a page in its back-forward cache anyway (Chrome
# may, despite no-store) gets its sockets closed when the page is put there, and a page shown again from there
# is loaded anew, so it asks for its session again.
# The address follows the session on the page: Next replaces the document in place, so the address the tab was
# opened with (/?sid=<first>) would stay and a reload would open the first session again. BokehJS copies the
# document's title into the browser's title; a session page's title is TITLE ("<sid> - manual inspection") and no
# other page's ends that way, so on every title change the script sets ?sid= to the session the title names, with
# history.replaceState (no reload, no new history entry). Unsaved changes are still lost on a reload.
_TITLE_SUFFIX = TITLE.split("{sid}", 1)[1]
_PAGE_SCRIPT = """<script>
(function () {
  const Native = window.WebSocket, sockets = [];
  window.WebSocket = class extends Native {
    constructor(...args) { super(...args); sockets.push(this); }
  };
  window.addEventListener("pagehide", (event) => {
    if (event.persisted) for (const s of sockets) { try { s.close(); } catch (e) { } }
  });
  window.addEventListener("pageshow", (event) => { if (event.persisted) location.reload(); });
  const suffix = """ + json.dumps(_TITLE_SUFFIX) + """;
  const follow = () => {
    const title = document.title;
    if (!title.endsWith(suffix) || title.length === suffix.length) return;
    const sid = title.slice(0, -suffix.length);
    const url = new URL(window.location.href);
    if (url.searchParams.get("sid") === sid) return;
    url.searchParams.set("sid", sid);
    history.replaceState(history.state, "", url.pathname + url.search + url.hash);
  };
  new MutationObserver(follow).observe(document.head, {subtree: true, childList: true, characterData: true});
})();
</script>"""

_template = None


def _page_template():
    """Bokeh's page with _PAGE_SCRIPT in its head, before Bokeh's own scripts."""
    global _template
    if _template is None:
        from bokeh.core.templates import get_env
        _template = get_env().from_string('{% extends "file.html.jinja" %}{% block preamble %}{% raw %}'
                                          + _PAGE_SCRIPT + '{% endraw %}{% endblock %}')
    return _template


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sid_argument(doc) -> str:
    ctx = doc.session_context
    req = getattr(ctx, "request", None) if ctx is not None else None
    values = (req.arguments if req is not None else {}).get("sid") or []
    v = values[0] if values else ""
    return (v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)).strip()


_LOGGERS = ("bearmind.inspect", "bm_examinator")  # the server's and the window's (save and side-file failures)


def _attach_series_log(paths) -> logging.Handler | None:
    try:
        paths.logs_dir.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(paths.series_log, encoding="utf-8")
    except OSError:
        _say(f"[WARN] the series log cannot be written: {paths.series_log}")
        return None
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    for name in _LOGGERS:
        logging.getLogger(name).addHandler(handler)
    return handler


def _detach_series_log(handler) -> None:
    if handler is None:
        return
    for name in _LOGGERS:
        logging.getLogger(name).removeHandler(handler)
    handler.close()


def serve(series_root: Path, sid: str | None = None, port: int | None = None, open_browser: bool = True,
          idle_exit_s: float | None = None, *, quiet_busy: bool = False) -> int:
    """Run the inspection server of the series in this thread until it is idle (or Ctrl+C).
    0 normal exit; 2 bad input; 3 already running (with quiet_busy without its console line)."""
    return InspectServer(series_root, sid, port, open_browser, idle_exit_s, quiet_busy).run()
