"""Actions that change a series: one implementation for the command line and the monitor window.

Every function returns an ActionResult with codes; the callers turn the codes into their own texts (the CLI
prints its console messages, the window uses failure_text). Unknown sessions or stages raise before anything is
written, so a typo never leaves a half-applied batch. Every write goes through registry.update_record /
config.update_yaml, which keeps it safe next to a running runner.
"""
import csv
import getpass
import io
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from bearmind import checks, config, fileio, registry, runner, scan, scan_view
from bearmind.registry import ALL_STAGES, SIDE_STAGES, STAGES, Decision, State
# One rule for "who waits for thresholds": it lives in runner, which counts by it too (heartbeat, status,
# summary.csv); actions re-exports it.
from bearmind.runner import THRESHOLD_KEYS, waits_for_thresholds  # noqa: F401
from bearmind.stages import WaitingForInput, gate
from bearmind.video import VideoArray

if TYPE_CHECKING:  # threshold_model imports this module
    from bearmind.threshold_model import Counters

log = logging.getLogger("bearmind.actions")


@dataclass
class ActionResult:
    ok: list = field(default_factory=list)        # sid the action was applied to
    failed: dict = field(default_factory=dict)    # sid -> (code, detail)
    warnings: list = field(default_factory=list)  # (sid, code)


class UnknownSession(ValueError):
    """Sessions that are not registered in the series; raised before any write."""

    def __init__(self, unknown, known=()):
        self.unknown = list(unknown)
        self.known = sorted(known)
        super().__init__(f"unknown session {', '.join(self.unknown)}")


_FAILURE_TEXT = {
    "no_suggestion": "No threshold suggestion yet: run the thresholds stage first, or enter the values by hand.",
    "invalid_suggestion": "The suggested thresholds are invalid: {detail}",
    "manual_result_missing": "The manual inspection result is not found. Save the cleaned file at {detail} "
                             "and repeat.",
    "no_split": "The session is not a stitched split recording, so there is nothing to confirm.",
    "no_failed_stage": "The session has no failed stage, so nothing was reset.",
    # the window's text (the CLI prints its own): the window has no force path, so it asks for nothing
    "already_passed": "Manual inspection already passed, so nothing was recorded. A new decision would make "
                      "autoinspection and export run again, and autoinspection is not reproducible run to run, "
                      "so the exported neurons could change.",
    "write_failed": "The write failed: {detail}",
}


def failure_text(code: str, detail: str) -> str:
    template = _FAILURE_TEXT.get(code, "The action failed ({code}): {detail}")
    return template.format(code=code, detail=detail)


def current_user() -> str:
    return getpass.getuser()


# --- validators (the CLI uses the same functions for its argument parser) ---

def gsig_error(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x != int(x) or x < 1:
        return f"--gsig must be a whole number >= 1, got {x}"
    return None


def min_corr_error(x):
    if not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 < x <= 1:
        return f"--min-corr must be a number above 0 and at most 1, got {x}"
    return None


def min_pnr_error(x):
    if not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
        return f"--min-pnr must be a finite number above 0, got {x}"
    return None


def threshold_error(gsig, min_corr, min_pnr):
    return gsig_error(gsig) or min_corr_error(min_corr) or min_pnr_error(min_pnr)


def preview_setting_error(x, name):
    """preview.tbin / preview.ssub: a whole number of frames / pixels averaged into one."""
    if isinstance(x, bool) or not isinstance(x, int) or x < 1:
        return f"{name} must be a whole number >= 1, got {x}"
    return None


# --- state helpers ---

def _records(paths) -> dict:
    return {r.sid: r for r in registry.all_records(paths)}


def check_sids(recs: dict, sids) -> None:
    unknown = [s for s in sids if s not in recs]
    if unknown:
        raise UnknownSession(unknown, recs)


def _first(text) -> str:
    return (str(text).splitlines() or [""])[0]


def config_problem(paths, e: BaseException) -> str:
    """'<file>: <first line of the error>' for a config that cannot be read; the file relative to the series."""
    f = getattr(e, "path", None) or getattr(e, "filename", None)
    if isinstance(e, config.ConfigError) and not e.first_line:
        return _first(e)  # rebuilt from its message, which starts with the file
    if isinstance(e, config.ConfigError):
        first = e.first_line
    elif isinstance(e, OSError) and e.strerror:
        first = e.strerror
    else:
        first = f"{type(e).__name__}: {_first(e)}"
    if f is None:
        return first
    try:
        name = paths.rel(f)
    except ValueError:  # outside the series (machine.yaml)
        name = str(f)
    return f"{name}: {first}"


def thresholds_choice(paths, rec) -> tuple[dict | None, str | None]:
    """(the session's thresholds, None); (None, None) when it has none; (None, why) when its config cannot be
    read. "Cannot tell" is never "no choice": a write meant for sessions without thresholds must leave such a
    session alone, or a typo in the series or mouse config would let it overwrite the session's own thresholds
    (its session file alone can still be read and written)."""
    try:
        cnmf = config.resolve(paths, sid=rec.sid, mouse=rec.mouse)["cnmf"]
        values = {k: cnmf.get(k) for k in THRESHOLD_KEYS}
    except Exception as e:  # not only ConfigError: a cnmf section that is not a mapping cannot be told either
        return None, config_problem(paths, e)
    return (values if all(v is not None for v in values.values()) else None), None


def gate_may_wait(rec) -> bool:
    """The part of gate_waits that needs the record only (no file read): not excluded, not passed, and
    WAITING or behind a finished CNMF-E. The monitor window checks it first on every refresh."""
    cnmf, g = rec.stages.get("cnmf"), rec.stages.get("gate")
    if rec.excluded or (g is not None and g.state is State.DONE):
        return False
    return (g is not None and g.state is State.WAITING) or (cnmf is not None and cnmf.state is State.DONE)


def gate_waits(paths, rec) -> bool:
    """The gate waits for a person now: WAITING, or (CNMF done) any state but DONE, since the runner may be
    checking it at this moment. A passed gate, or one holding a decision that counts, is not taken. The one
    definition of "waits for manual inspection": the window's count and its "for all waiting" action use it."""
    if not gate_may_wait(rec):
        return False
    try:
        cfg = config.resolve(paths, sid=rec.sid, mouse=rec.mouse)
    except Exception:  # a broken session config is shown by status; the decision counts once it is fixed
        cfg = {"gate": {"enabled": True}}
    try:
        gate.run(paths, rec, cfg)
    except WaitingForInput as w:
        return w.what == "manual_inspection"
    return False


def gate_passed(rec) -> bool:
    g = rec.stages.get("gate")
    return g is not None and g.state is State.DONE


def counted_gate_decision(paths, rec):
    """The latest manual-inspection decision when it counts now: the gate passed, or the gate's rule would pass
    on it (gate.run, R28: newer than the current CNMF-E output; a "cleaned" one with its result file, newer than
    the estimates). None when there is none or it does not count."""
    found = [d for d in rec.decisions if d.what == "manual_inspection"]
    if not found:
        return None
    if gate_passed(rec):
        return found[-1]
    try:
        # the decision itself is judged, whatever the session's gate setting: a disabled gate passes without one
        gate.run(paths, rec, {"gate": {"enabled": True}})
    except WaitingForInput:
        return None
    return found[-1]


def _side_cfg(rec, paths):
    """The session's config when it has a FAILED side stage (is that preview still on?); else None, not read."""
    if not any(rec.stages.get(s) and rec.stages[s].state is State.FAILED for s in SIDE_STAGES):
        return None
    try:
        return config.resolve(paths, sid=rec.sid, mouse=rec.mouse)
    except Exception:  # a broken config is shown by status; every failed preview counts meanwhile
        return None


def failed_stage(rec, paths):
    """runner.first_failed: the first failed main stage, else the first failed preview that is on."""
    return runner.first_failed(rec, _side_cfg(rec, paths))


def retry_stages(rec, paths) -> list:
    """runner.retry_stages: what retry_failed resets for the session ([] when nothing failed)."""
    return runner.retry_stages(rec, _side_cfg(rec, paths))


def retry_plan(paths, sids) -> dict:
    """sid -> retry_stages, for a confirmation that says what will be reset; an unknown sid gets []."""
    recs = _records(paths)
    return {sid: retry_stages(recs[sid], paths) if sid in recs else [] for sid in sids}


def waiting_gate_sids(paths) -> list:
    return [s for s, r in sorted(_records(paths).items()) if gate_waits(paths, r)]


def waiting_threshold_sids(paths) -> list:
    view = runner.StageView(paths)
    return [s for s, r in sorted(_records(paths).items()) if waits_for_thresholds(view, r)]


def failed_sids(paths) -> list:
    return [s for s, r in sorted(_records(paths).items()) if not r.excluded and failed_stage(r, paths) is not None]


# n_blobs, single_frac, n_mirror_blobs: what the person saw, threshold_model.counters, counted in the area the
# suggestion uses (valid_area), so rows of sessions whose maps differ only by rounding noise compare
CHOICE_COLUMNS = ("sid", "mouse", "when", "who", "source", "suggested_gSig", "suggested_min_corr",
                  "suggested_min_pnr", "suggested_method", "gSig", "min_corr", "min_pnr", "n_blobs",
                  "single_frac", "n_mirror_blobs")


PENDING_CHOICES = "threshold_choices.pending.csv"  # next to the log: rows the log would not take yet
CHOICE_NOT_LOGGED = "choice_log_not_written"  # warning: the row waits in PENDING_CHOICES
CHOICE_ONLY_IN_LOG = "choice_log_only_in_log"  # warning: the pending file failed too; the row is a log WARNING
CHOICE_PENDING_KEPT = "choice_pending_kept"  # warning: the row is in the log; the pending file cannot be read
MAPS_OUT_OF_DATE = "maps_out_of_date"  # warning of accept_suggested: existing maps need review


def _csv_text(rows, header: bool) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, CHOICE_COLUMNS, lineterminator="\n")
    if header:
        w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _empty(f) -> bool:
    return not f.exists() or f.stat().st_size == 0


def _choice_rows(f) -> list:
    """The rows of a choice CSV ([] when absent); OSError, ValueError (not UTF-8) or csv.Error when unreadable."""
    if not f.exists():
        return []
    with io.StringIO(fileio.read_text(f), newline="") as fh:
        return [{k: r.get(k) or "" for k in CHOICE_COLUMNS} for r in csv.DictReader(fh)]


def _not_logged(waiting, target) -> list:
    """The pending rows that are not in the log yet, by (sid, when): a pending file that could not be removed
    after a flush (a viewer holds it) still holds rows the log has."""
    if not waiting:
        return []
    try:
        logged = {(r["sid"], r["when"]) for r in _choice_rows(target)}
    except (ValueError, csv.Error):  # a log edited into something unreadable: nothing to compare with
        return waiting
    return [r for r in waiting if (r["sid"], r["when"]) not in logged]


def _log_choice(paths, rec, who: str, source: str, gsig, min_corr, min_pnr, counters, when: str) -> str | None:
    """One row per choice, next to the suggestion it answers: the decision log keeps only the chosen values,
    and the suggestion in the record is replaced when the thresholds stage re-runs.

    The thresholds are written by then, so a log that cannot be written (open in Excel) must not fail the choice:
    the row waits in PENDING_CHOICES, and the next append that works writes the waiting rows first, in their
    order, each once. Returns None, CHOICE_NOT_LOGGED, CHOICE_ONLY_IN_LOG (the pending file failed too: the row
    is in the log as a WARNING) or CHOICE_PENDING_KEPT (the row is in the log, but the pending file cannot be
    read, so its rows stay there)."""
    th = rec.stages.get("thresholds")
    sug = (th.metrics.get("suggested") if th is not None else None) or {}
    row = {"sid": rec.sid, "mouse": rec.mouse, "when": when, "who": who, "source": source,
           "suggested_gSig": sug.get("gSig"), "suggested_min_corr": sug.get("min_corr"),
           "suggested_min_pnr": sug.get("min_pnr"), "suggested_method": sug.get("method"),
           "gSig": gsig, "min_corr": min_corr, "min_pnr": min_pnr}
    if counters is not None:
        row.update(n_blobs=counters.n_blobs, single_frac=counters.single_frac,
                   n_mirror_blobs=counters.n_mirror_blobs)
    row = {k: "" if row.get(k) is None else row[k] for k in CHOICE_COLUMNS}
    target = paths.threshold_choices_csv
    pending = target.with_name(PENDING_CHOICES)
    written, kept = False, None
    try:
        # both locks: a writer that keeps its row in the pending file meanwhile must not be flushed half-way
        with fileio.file_lock(target), fileio.file_lock(pending):
            try:
                waiting = _choice_rows(pending)
            except (OSError, ValueError, csv.Error) as e:
                # it must not hold up the log: the new row goes in, the pending file stays as it is
                waiting, kept = [], e
            fileio.append_text(target, _csv_text(_not_logged(waiting, target) + [row], header=_empty(target)))
            written = True
            if waiting:
                try:
                    pending.unlink()
                except OSError as e:  # held by a viewer: its rows are skipped by the next flush (_not_logged)
                    log.warning("the rows of %s are in %s now, but the file cannot be removed yet: %s", pending,
                                target, runner._one_line(e))
        if kept is not None:
            log.warning("%s cannot be read (%s); the new choice went into %s, the waiting rows stay", pending,
                        runner._one_line(kept), target)
            return CHOICE_PENDING_KEPT
        return None
    except OSError as e:
        if written:  # the row is in the log; only a lock could not be released
            return None if kept is None else CHOICE_PENDING_KEPT
        why = runner._one_line(e)
    try:
        with fileio.file_lock(pending):
            fileio.append_text(pending, _csv_text([row], header=_empty(pending)))
    except OSError as e:
        log.warning("threshold choice not logged: %s and %s cannot be written (%s; %s); the row: %s", target,
                    pending, why, runner._one_line(e), row)
        return CHOICE_ONLY_IN_LOG
    log.warning("threshold choice log %s cannot be written (%s); the row was kept in %s", target, why, pending)
    return CHOICE_NOT_LOGGED


def _write_thresholds(paths, rec, gsig, min_corr, min_pnr, who: str, source: str, counters) -> str | None:
    """The thresholds, the decision, then the choice log; returns the choice log's warning code, if any."""
    now = datetime.now().isoformat(timespec="milliseconds")
    config.update_yaml(paths.session_config(rec.sid), {"cnmf": {"gSig": gsig, "min_corr": min_corr,
                                                                "min_pnr": min_pnr}})
    value = f"gSig={gsig} min_corr={min_corr} min_pnr={min_pnr}"
    registry.update_record(paths, rec.sid, lambda r: r.decisions.append(Decision("thresholds", value, who, now)))
    # the CSV log comes last: if a write above fails, the log never claims a choice the config does not hold
    return _log_choice(paths, rec, who, source, gsig, min_corr, min_pnr, counters, now)


def _warn_excluded(res: ActionResult, rec) -> None:
    if rec.excluded:
        res.warnings.append((rec.sid, "excluded_session"))


# --- actions ---

def _decide(paths, sids, what: str, value: str, who: str, comment: str | None = None) -> None:
    now = datetime.now().isoformat(timespec="milliseconds")  # same format as gate.decide

    def change(rec):
        text = comment or (exclusion_reason(rec) if what == "exclude" and value == "true" else None)
        rec.decisions.append(Decision(what, value, who, now, text))
        rec.excluded = scan.evaluate_excluded(rec)  # the same rule as the scan: the latest decision wins

    for sid in sids:
        registry.update_record(paths, sid, change)


def exclusion_reason(rec) -> str | None:
    decision = next((d for d in reversed(rec.decisions) if d.what == "exclude"), None)
    return decision.comment if decision is not None and decision.value == "true" else None


def set_manual_waves(paths, sid, observed, who):
    """Record a session observation even if the session is subsequently excluded."""
    def change(rec):
        present = any(a.code == "manual_calcium_waves" for a in rec.anomalies)
        if present == observed:
            return
        if observed:
            rec.anomalies.append(registry.Anomaly(
                "manual_calcium_waves", "warning", "Calcium waves observed during manual inspection.",
                data={"source": "manual_inspection", "who": who,
                      "when": datetime.now().isoformat(timespec="seconds")}))
        else:
            rec.anomalies = [a for a in rec.anomalies if a.code != "manual_calcium_waves"]
    registry.update_record(paths, sid, change)


def set_bad_frames(paths, sid, ranges, action, who, *, clear=False):
    from bearmind import bad_frames

    rec = registry.load_record(paths, sid)
    normalized = bad_frames.normalize(ranges, rec.n_frames)
    patch = {"bad_frames": [list(span) for span in normalized]} if ranges else {}
    if action is not None:
        patch["bad_frames_action"] = action
    if clear:
        config.update_yaml(paths.session_config(sid), {}, remove=("bad_frames", "bad_frames_action"))
    else:
        config.update_yaml(paths.session_config(sid), patch)
    _decide(paths, [sid], "bad_frames", bad_frames.label(normalized) or "none", who, action)
    return normalized


def set_excluded(paths, sids, excluded: bool, who: str, comment: str | None = None) -> ActionResult:
    recs = _records(paths)
    sids = list(sids)
    check_sids(recs, sids)
    res = ActionResult()
    for sid in sids:
        if not excluded and recs[sid].fps is None:
            res.warnings.append((sid, "no_fps_stays_excluded"))
        elif not excluded and any(a.code == "not_found_in_scan" for a in recs[sid].anomalies):
            res.warnings.append((sid, "not_found_stays_excluded"))  # scan.evaluate_excluded always excludes it
    reason = ((comment or "").strip() or None) if excluded else None
    _decide(paths, sids, "exclude", "true" if excluded else "false", who, reason)
    res.ok = sids
    return res


def include_targets(paths, sids) -> tuple[list[str], list[str]]:
    """(the sessions a person excluded, the sessions an anomaly excluded) among sids; sessions that are not
    excluded are in neither. The window's Include lifts only the first kind, as the Scan tab's does: an error
    anomaly's exclusion is lifted by fixing the files and Rescan, or by Accept / Confirm stitch on the Scan tab,
    never silently. The CLI's `decide include` still overrides it (the operator's tool). Reads only."""
    recs = _records(paths)
    sids = list(sids)
    check_sids(recs, sids)
    by = {sid: scan_view.excluded_by(recs[sid]) for sid in sids}
    return [s for s in sids if by[s] == "you"], [s for s in sids if by[s] == "anomaly"]


def accept_mismatch(paths, sids, who: str) -> ActionResult:
    recs = _records(paths)
    sids = list(sids)
    check_sids(recs, sids)
    res = ActionResult()
    for sid in sids:
        if not any(a.code == "frames_ts_mismatch" and a.level == "error" for a in recs[sid].anomalies):
            res.warnings.append((sid, "no_mismatch_error"))
    now = datetime.now().isoformat(timespec="milliseconds")  # same format as _decide

    def change(rec):
        rec.decisions.append(Decision("accept_mismatch", scan.mismatch_fingerprint(rec), who, now))
        rec.excluded = scan.evaluate_excluded(rec)

    for sid in sids:
        registry.update_record(paths, sid, change)
    res.ok = sids
    return res


def confirm_stitch(paths, sids, who: str) -> ActionResult:
    """Mark the stitch of a split recording as reviewed (only for the warning level: an error-level split
    cannot be stitched, so there is nothing to confirm). The decision's value is the stitch it confirms
    (scan.stitch_fingerprint), so a part added or removed later needs a new confirmation. A stitch that is
    already confirmed gets the warning already_confirmed and no second decision."""
    recs = _records(paths)
    sids = list(sids)
    check_sids(recs, sids)
    res = ActionResult()
    todo = []
    for sid in sids:
        if scan.stitch_confirmed(recs[sid]):
            res.warnings.append((sid, "already_confirmed"))
        elif any(a.code == "split_recording" and a.level == "warning" and not a.data.get("stage")
               for a in recs[sid].anomalies):
            todo.append(sid)
        else:
            res.failed[sid] = ("no_split", "")
    # not _decide: this decision does not touch the exclusion, which the scan re-evaluates anyway
    now = datetime.now().isoformat(timespec="milliseconds")
    for sid in todo:
        registry.update_record(paths, sid, lambda rec: rec.decisions.append(
            Decision("stitch_confirmed", scan.stitch_fingerprint(rec.parts), who, now)))
        res.ok.append(sid)
    return res


def rescan(paths, progress=None):
    """Scan the series again and return the Scan tab's model. Manual decisions stay; the scan re-evaluates
    the exclusion, so an anomaly-based one clears once the files are fixed.
    Next to a running batch a rescan can flip a session's `excluded` (fixed files re-include it, new errors
    exclude it); the tab asks for confirmation then."""
    scan.scan_series(paths.root, progress)
    return scan_view.scan_view(paths)


def gate_not_needed(paths, sids, who: str, force: bool = False) -> ActionResult:
    recs = _records(paths)
    sids = waiting_gate_sids(paths) if sids is None else list(sids)
    check_sids(recs, sids)
    res = ActionResult()
    for sid in sids:
        _warn_excluded(res, recs[sid])
        if gate_passed(recs[sid]) and not force:
            res.failed[sid] = ("already_passed", "")
            continue
        gate.decide(paths, sid, "not_needed", who)
        res.ok.append(sid)
    return res


def gate_cleaned(paths, sid: str, who: str) -> ActionResult:
    # the session's record only (the server's Save results calls this; a series has dozens of records); all are
    # read only to refuse an unknown session as check_sids does, and a name that is not a file of the registry
    # folder is unknown
    f = paths.registry_file(sid)
    if f.parent != paths.registry_file("x").parent or not f.is_file():
        check_sids(_records(paths), [sid])
    rec = registry.load_record(paths, sid)
    if rec.sid != sid:  # the file system ignores case (Windows); session names do not
        raise UnknownSession([sid], [r.sid for r in registry.all_records(paths)])
    res = ActionResult()
    _warn_excluded(res, rec)
    manual = paths.manual_result(sid)
    if not manual.exists():
        res.failed[sid] = ("manual_result_missing", str(manual))
        return res
    gate.decide(paths, sid, "cleaned", who)
    res.ok.append(sid)
    return res


def rerun_from(paths, sids, stage: str, who: str) -> ActionResult:
    if stage not in ALL_STAGES:
        raise ValueError(f"unknown stage {stage!r}; stages: {', '.join(ALL_STAGES)}")
    sids = list(sids)
    check_sids(_records(paths), sids)
    res = ActionResult()
    for sid in sids:
        runner.reset_from(paths, sid, stage, who)
        res.ok.append(sid)
    return res


def keep_stage_result(paths, sid, stage, who: str) -> None:
    check_sids(_records(paths), [sid])
    runner.keep_result(paths, sid, stage, who)


def retry_failed(paths, sids, who: str) -> ActionResult:
    recs = _records(paths)
    sids = failed_sids(paths) if sids is None else list(sids)
    check_sids(recs, sids)
    res = ActionResult()
    for sid in sids:
        stages = retry_stages(recs[sid], paths)  # a failed preview alone: only the preview is reset
        if not stages:
            res.failed[sid] = ("no_failed_stage", "")
            continue
        for stage in stages:
            runner.reset_from(paths, sid, stage, who)
        res.ok.append(sid)
    return res


@dataclass
class RecheckRow:
    sid: str
    before: str  # worst level of the MC checks as stored ("none" without checks)
    after: str
    note: str = ""  # why the session was skipped; empty when it was rechecked


def _worst(found) -> str:
    levels = {c.level for c in found}
    return "error" if "error" in levels else "warning" if "warning" in levels else "ok" if levels else "none"


def recheck_mc(paths, sids=None) -> list[RecheckRow]:
    """Re-evaluate the checks of the finished MC stages from the shifts file and a few frames of the MC video.

    MC does not run again. Only the max shift keys of the stored metrics and the checks are rewritten: crop,
    n_frames and the rest stay, because the CNMF-E hash reads them. The record is left alone when its MC stage
    changed while the files were read.
    """
    from bearmind.stages import mc  # imports CaImAn code: not at the start of every command
    recs = _records(paths)
    sids = sorted(recs) if sids is None else list(sids)
    check_sids(recs, sids)
    rows = []
    for sid in sids:
        rec = recs[sid]
        st = rec.stages.get("mc")
        if st is None or st.state is not State.DONE:
            continue
        before = _worst(st.checks)
        if not (paths.mc_shifts(sid).is_file() and paths.mc_video(sid).is_file()):
            rows.append(RecheckRow(sid, before, before, "MC outputs missing"))
            continue
        try:
            cfg = config.resolve(paths, sid=sid, mouse=rec.mouse)
            shifts = np.load(paths.mc_shifts(sid))
            new = mc.shift_metrics(shifts, VideoArray(paths.mc_video(sid)), cfg["checks"]["mc_black_frame_mean"])
            metrics = {**st.metrics, **new}
            found = checks.evaluate("mc", metrics, [], cfg)
        except Exception as e:  # one broken session must not stop the others
            rows.append(RecheckRow(sid, before, before, f"cannot recheck: {_first(e)}"))
            continue
        read = (st.params_hash, st.finished)
        changed = []

        def change(r):
            cur = r.stages.get("mc")
            if cur is None or (cur.params_hash, cur.finished) != read or cur.state is not State.DONE:
                changed.append(True)
                return
            cur.metrics = {**cur.metrics, **new}
            cur.checks = found

        registry.update_record(paths, sid, change)
        if changed:
            rows.append(RecheckRow(sid, before, before, "MC stage changed meanwhile"))
        else:
            rows.append(RecheckRow(sid, before, _worst(found)))
    return rows


def set_previews(paths, enabled: bool, tbin: int | None = None, ssub: int | None = None) -> None:
    """The preview checkbox and its downsampling, in the series config (section preview); None keeps a setting.
    The runner rereads the configs on every loop, so a running batch makes the previews of every session whose
    MC / CNMF-E is done, without running those again. Bad values raise ValueError before anything is written."""
    patch = {"enabled": bool(enabled)}
    for name, value in (("tbin", tbin), ("ssub", ssub)):
        if value is None:
            continue
        bad = preview_setting_error(value, name)
        if bad:
            raise ValueError(bad)
        patch[name] = int(value)
    config.update_yaml(paths.series_config, {"preview": patch})


def set_thresholds(paths, sid: str, gsig, min_corr, min_pnr, *, who: str = "", source: str = "cli",
                   counters: "Counters | None" = None) -> ActionResult:
    bad = threshold_error(gsig, min_corr, min_pnr)
    if bad:
        raise ValueError(bad)
    recs = _records(paths)
    check_sids(recs, [sid])
    res = ActionResult()
    _warn_excluded(res, recs[sid])
    logged = _write_thresholds(paths, recs[sid], int(gsig), min_corr, min_pnr, who, source, counters)
    res.ok.append(sid)
    if logged:
        res.warnings.append((sid, logged))
    return res


def accept_suggested(paths, sids, *, who: str = "") -> ActionResult:
    """The suggestion of each session (None: every session waiting for thresholds). Maps the batch recomputes
    first (an earlier stage out of date) get the warning MAPS_OUT_OF_DATE and no write: the runner would apply
    the suggestion to new maps nobody has seen, as the window refuses too."""
    recs = _records(paths)
    view = runner.StageView(paths)
    sids = [s for s, r in sorted(recs.items()) if waits_for_thresholds(view, r)] if sids is None else list(sids)
    check_sids(recs, sids)
    res = ActionResult()
    for sid in sids:
        th = recs[sid].stages["thresholds"]
        sug = th.metrics.get("suggested") if th.state is State.DONE else None
        if not sug:
            res.failed[sid] = ("no_suggestion", "")
            continue
        if view.problem(recs[sid]) is None and not view.current_through(recs[sid], "thresholds"):
            res.warnings.append((sid, MAPS_OUT_OF_DATE))
            continue
        bad = threshold_error(sug.get("gSig"), sug.get("min_corr"), sug.get("min_pnr"))
        if bad:
            res.failed[sid] = ("invalid_suggestion", bad)
            continue
        _warn_excluded(res, recs[sid])
        logged = _write_thresholds(paths, recs[sid], int(sug["gSig"]), sug["min_corr"], sug["min_pnr"], who,
                                   "accept_suggested", None)
        res.ok.append(sid)
        if logged:
            res.warnings.append((sid, logged))
    return res


@dataclass
class MousePlan:
    """What apply_to_mouse does to each session of a mouse (sids in order); the window lists it before the write."""
    will_get: list = field(default_factory=list)
    keep_own: list = field(default_factory=list)   # has thresholds: never overwritten, its CNMF-E would re-run
    excluded: list = field(default_factory=list)   # left alone
    cnmf_done: list = field(default_factory=list)  # in will_get with CNMF-E done (config lost them): it re-runs
    unreadable: list = field(default_factory=list)  # (sid, why): its config cannot be read, so it is left alone


def _mouse_plan(paths, mouse: str) -> tuple[MousePlan, dict]:
    recs = _records(paths)
    mine = {sid: rec for sid, rec in sorted(recs.items()) if rec.mouse == mouse}
    if not mine:  # a typo or a mouse whose sessions are gone: raises before any write, as an unknown session
        raise UnknownSession([mouse], {r.mouse for r in recs.values()})
    plan = MousePlan()
    for sid, rec in mine.items():
        # excluded first: the runner ignores an excluded session, so that is its warning even when it has a choice
        if rec.excluded:
            plan.excluded.append(sid)
            continue
        chosen, why = thresholds_choice(paths, rec)
        if why is not None:
            plan.unreadable.append((sid, why))
        elif chosen is not None:
            plan.keep_own.append(sid)
        else:
            plan.will_get.append(sid)
            cnmf = rec.stages.get("cnmf")
            if cnmf is not None and cnmf.state is State.DONE:
                plan.cnmf_done.append(sid)
    return plan, mine


def mouse_plan(paths, mouse: str) -> MousePlan:
    return _mouse_plan(paths, mouse)[0]


def apply_to_mouse(paths, mouse: str, gsig: int, min_corr: float, min_pnr: float, who: str, *,
                   shown: str | None = None, counters: "Counters | None" = None) -> ActionResult:
    """The same thresholds for every session of the mouse that has none (mouse_plan). A session with a choice is
    never overwritten (its CNMF-E would re-run), and an excluded one or one whose config cannot be read is left
    alone: each gets a warning. A session that cannot be written goes into `failed` (write_failed) and the others
    are still written: stopping half-way would leave the mouse partly written without saying which part.
    `counters`: what the person saw on the maps of the session `shown`; only its row in the choice log gets them."""
    bad = threshold_error(gsig, min_corr, min_pnr)
    if bad:
        raise ValueError(bad)
    plan, mine = _mouse_plan(paths, mouse)
    unreadable = dict(plan.unreadable)
    res = ActionResult()
    for sid, rec in mine.items():
        if sid in plan.excluded:
            res.warnings.append((sid, "excluded_session"))
        elif sid in unreadable:
            res.warnings.append((sid, "config_unreadable"))
        elif sid in plan.keep_own:
            res.warnings.append((sid, "already_chosen"))
        else:
            try:
                logged = _write_thresholds(paths, rec, int(gsig), min_corr, min_pnr, who, "window_mouse",
                                           counters if sid == shown else None)
            except Exception as e:  # a locked file, a session config broken since the plan: this session only
                res.failed[sid] = ("write_failed", runner._one_line(e))
                continue
            res.ok.append(sid)
            if logged:
                res.warnings.append((sid, logged))
    return res


def export_summary(paths, dest: Path) -> Path:
    """The same table `run_bearmind status` writes to summary.csv (same records, problems, broken files)."""
    state = runner.series_state(paths)
    df = runner.summary(paths, state.records, problems=state.problems, broken=state.broken, view=state.view)
    df.to_csv(dest, index=False, encoding="utf-8", lineterminator="\n")
    return dest
