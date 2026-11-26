"""Read advisory artifact findings without loading estimates or detector dependencies."""
from functools import lru_cache
import json

from bearmind import fileio
from bearmind.registry import State


VERSION = 1


def source_stamp(rec):
    if rec.stages.get("cnmf") is None or rec.stages["cnmf"].state is not State.DONE:
        return None
    # Expert decisions can change without altering these detector inputs.
    stages = [rec.stages.get(name) for name in ("crop", "mc", "cnmf")]
    return [rec.n_frames, rec.fps, *[[s.finished, s.params_hash, s.outputs] if s else None for s in stages]]


@lru_cache(maxsize=4)
def _read(path, modified, size):
    data = json.loads(fileio.read_text(path))
    entries = data.get("sessions")
    return entries if data.get("version") == VERSION and isinstance(entries, dict) else {}


def load(paths):
    """Refresh when the separate hints file is replaced. Missing hints are optional."""
    path = paths.artifact_hints
    try:
        stat = path.stat()
        return _read(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return {}


def for_record(entries, rec):
    if rec is None:
        return None
    entry = entries.get(rec.sid)
    if not isinstance(entry, dict) or entry.get("source") != source_stamp(rec):
        return None
    return entry.get("hints")


def summary(hints):
    waves = hints["waves"]
    labels = []
    if waves["events"]:
        label = "Extensive waves" if waves["severe"] else "Waves"
        labels.append(f"{label} ({len(waves['events'])})")
    if hints["edges"]:
        labels.append(f"Edge ({len(hints['edges'])})")
    return " · ".join(labels)
