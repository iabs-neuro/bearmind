"""Run the recording checks on raw inputs without changing the series registry or stage outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path

from bearmind import config, scan
from bearmind.paths import SeriesPaths


def _review(paths, sid, items):
    import cv2

    from bearmind import bad_frames
    from bearmind import registry
    from bearmind.timestamps import session_time_s
    from bearmind.video import SessionReader

    cv2.setNumThreads(1)
    parts, mode, n_frames, fps, info, anomalies, _ = scan._build_record(
        paths, sid, items, config.resolve(paths, sid=sid)["scan"])
    rec = registry.load_record(paths, sid)
    source = replace(rec, parts=parts, mode=mode, n_frames=n_frames, fps=fps, fps_info=info, anomalies=anomalies)
    # Inspect the unmatched video tail too. Keep the scanned input when reconstructing its time axis.
    extras = {a.data.get("part", 0): a.data["diff"] for a in anomalies
              if a.code == "frames_ts_mismatch" and a.data["diff"] > 0}
    raw_parts = [replace(part, n_frames=part.n_frames + extras.get(i, 0)) for i, part in enumerate(parts)]
    raw_count = sum(part.n_frames for part in raw_parts)
    raw = replace(source, parts=raw_parts, n_frames=raw_count)
    meter = bad_frames.StripeMeter()
    fps = fps or rec.fps
    reader = SessionReader(paths.root, raw, on_raw=meter.add)
    decoded = sum(len(chunk) for chunk in reader.iter_chunks(8))
    if decoded != raw_count or not decoded:
        raise ValueError(f"{sid}: decoded {decoded} of {raw_count} frames")
    try:
        times = session_time_s(paths, source, after_mc=False)
        if len(times) != n_frames or any(i != len(parts) - 1 for i in extras):
            times = None
    except (OSError, ValueError, TypeError):
        times = None
    stripes, dark_count = meter.findings()
    ranges = [("dark_start", 0, dark_count - 1)] if dark_count else []
    ranges += [("stripe", first, last) for first, last in
               bad_frames.ranges_from_indices(i for i in stripes if i >= dark_count)]
    events = []
    for kind, first, last in ranges:
        actual = times is not None and last < len(times)
        start = float(times[first]) if actual else first / fps if fps else None
        duration = bad_frames.duration_s(first, last, times if actual else None, fps) if fps else None
        events.append({"kind": kind, "first": first, "last": last, "start_s": start, "duration_s": duration,
                       "time_basis": "timestamps" if actual else "fps"})
    return {"sid": sid, "frames": decoded, "time_basis": "timestamps" if times is not None else "fps",
            "events": events, "scan": [{"code": a.code, "message": a.message, "data": a.data} for a in anomalies]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    parser.add_argument("--sid", nargs="+", help="Sessions to check. The default checks every raw session.")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    paths = SeriesPaths(args.series)
    found, _ = scan._walk(paths)
    sids = args.sid or sorted(found)
    if missing := set(sids) - found.keys():
        parser.error(f"Unknown sessions: {', '.join(sorted(missing))}")
    if not sids or args.workers < 1:
        parser.error("A recording and at least one worker are required.")
    failed = False
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(_review, paths, sid, found[sid]): sid for sid in sids}
        for job in as_completed(jobs):
            try:
                result = job.result()
            except Exception as error:
                failed = True
                result = {"sid": jobs[job], "error": str(error)}
            print(json.dumps(result), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
