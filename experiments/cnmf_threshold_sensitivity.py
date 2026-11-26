"""Plan or run the one-session LT1 CNMF-E threshold sensitivity pilot."""
import argparse
import csv
from hashlib import sha256
import html
import json
from importlib.metadata import version
import os
from pathlib import Path
import shutil

# The parent and spawned fit workers use the same BLAS settings on every variant.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cnmf_tsub_comparison as bench
import numpy as np

from bearmind import fileio, registry
from bearmind.timestamps import session_time_s
from bearmind.video import VideoArray


SESSION = "LT1_J03_2D"
SERIES = Path(r"H:\Projects\LT1\CalciumData")
OUTPUT = Path(r"C:\Users\User\bearmind_runs\lt1-threshold-sensitivity")
CORR_STEP, PNR_STEP = 0.02, 2.0
POOL = 16
IOU_MIN = 0.5


def _signature(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def plan():
    params, shape = bench.production_params(SESSION)
    c0, p0 = params["min_corr"], params["min_pnr"]
    if params["tsub"] != 1:
        raise ValueError(f"{SESSION}: the pilot requires tsub=1")
    specs = {}
    # Run the centre and its repeat first, then the axes and the corners.
    for name, dc, dp in (("reference", 0, 0), ("reference_repeat", 0, 0),
                         ("corr_low", -1, 0), ("corr_high", 1, 0),
                         ("pnr_low", 0, -1), ("pnr_high", 0, 1),
                         ("low_low", -1, -1), ("low_high", -1, 1),
                         ("high_low", 1, -1), ("high_high", 1, 1)):
        specs[name] = {"tsub": 1, "pool": POOL, "min_corr": round(c0 + dc * CORR_STEP, 4),
                       "min_pnr": round(p0 + dp * PNR_STEP, 4)}
    paths = bench.series_paths()
    record = bench.registry(SESSION)
    times = session_time_s(paths, registry.load_record(paths, SESSION))
    if len(times) != shape[0] or not np.all(np.diff(times) > 0):
        raise ValueError(f"{SESSION}: MC video and timestamps must have the same monotonic frame axis")
    manual = paths.manual_result(SESSION)
    cnmf_stage = bench.REPO / "bearmind" / "stages" / "cnmf.py"
    code = [Path(__file__), Path(bench.__file__), cnmf_stage]
    return {"sid": SESSION, "shape": shape, "mc_video": _signature(paths.mc_video(SESSION)),
            "cnmf_reference": _signature(paths.estimates(SESSION)),
            "manual_reference": _signature(manual) if manual.is_file() else None,
            "time_axis": sha256(times.astype("<f8", copy=False).tobytes()).hexdigest(),
            "batch_cnmf_workers": record["stages"]["cnmf"]["metrics"].get("patch_workers"),
            "caiman_version": version("caiman"), "numpy_version": version("numpy"),
            "implementation": {p.name: sha256(p.read_bytes()).hexdigest() for p in code},
            "openblas_num_threads": 1, "params": params, "specs": specs}


def _accepted(path):
    estimates = bench.load_est(path)
    ids = np.flatnonzero(estimates["acc"])
    return {"A": estimates["A"][:, ids], "C": estimates["C"][ids], "ids": ids,
            "snr": estimates["snr"][ids], "rval": estimates["rval"][ids],
            "n_all": estimates["n"]}


def _match(reference, other, dims):
    i, j, overlap, iou = bench.match(bench.footprint_masks(reference["A"], dims),
                                     bench.footprint_masks(other["A"], dims))
    valid = overlap >= IOU_MIN
    i, j, overlap = i[valid], j[valid], overlap[valid]
    trace_r, _ = bench.pair_metrics(reference, other, i, j)
    lost = np.setdiff1d(np.arange(len(reference["ids"])), i)
    new = np.setdiff1d(np.arange(len(other["ids"])), j)
    return {"pairs": list(zip(i.tolist(), j.tolist(), overlap.tolist(), trace_r.tolist())),
            "lost": lost, "new": new, "possible_splits": int(((iou >= .2).sum(axis=1) > 1).sum()),
            "possible_merges": int(((iou >= .2).sum(axis=0) > 1).sum()),
            "median_trace_r": bench._med(trace_r)}


def _write_csv(path, rows):
    def write(out):
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fileio.write_atomic(path, write, newline="")


def _gallery(dest, name, arrays, video, times, dims):
    """Show up to 15 new and 15 lost candidates with a footprint, trace and a frame near its peak."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    paths = []
    for kind, data, ids in arrays:
        # Sample across the SNR distribution so the gallery includes both weak and strong candidates.
        ordered = ids[np.argsort(data["snr"][ids])]
        if len(ordered) > 15:
            ordered = ordered[np.linspace(0, len(ordered) - 1, 15).astype(int)]
        if len(ordered) == 0:
            continue
        fig = Figure(figsize=(10, 2.0 * len(ordered)), layout="constrained")
        FigureCanvasAgg(fig)
        for index, axes in zip(ordered, fig.subplots(len(ordered), 3, squeeze=False)):
            trace = data["C"][index]
            peak = int(np.argmax(trace))
            spatial = data["A"][:, index].toarray().reshape(dims, order="F")
            y, x = np.unravel_index(np.argmax(spatial), dims)
            crop = np.s_[max(0, y - 22):y + 23, max(0, x - 22):x + 23]
            axes[0].imshow(spatial[crop], cmap="magma")
            axes[0].set_title(f"#{data['ids'][index]}  SNR {data['snr'][index]:.2f}")
            axes[1].plot(times, trace, linewidth=.5)
            axes[1].axvline(times[peak], color="tab:red", linewidth=1)
            axes[1].set_xlabel("Time (s)")
            axes[2].imshow(video[peak][crop], cmap="gray")
            axes[2].set_title(f"MC frame {peak}")
            for axis in (axes[0], axes[2]):
                axis.axis("off")
        target = dest / f"{name}_{kind}.png"
        fileio.write_atomic(target, lambda f: fig.savefig(f, dpi=105, format="png"), binary=True)
        paths.append((kind, target.name))
    return paths


def report(dest, design, *, galleries=True):
    ref_path = dest / "reference_estimates.pickle"
    ref = _accepted(ref_path)
    dims = tuple(design["shape"][1:])
    manual_info = design["manual_reference"]
    manual = None
    if manual_info is not None:
        manual_path = Path(manual_info[0])
        if _signature(manual_path) != manual_info:
            raise ValueError("The manual reference changed during the experiment.")
        manual = _accepted(manual_path)
    results, details, figures = [], [], {}
    files = list(design["specs"])
    if galleries:
        mc = Path(design["mc_video"][0])
        if _signature(mc) != design["mc_video"]:
            raise ValueError("The reference MC video changed during the experiment.")
        video = VideoArray(mc)
        paths = bench.series_paths()
        times = session_time_s(paths, registry.load_record(paths, SESSION))
        if sha256(times.astype("<f8", copy=False).tobytes()).hexdigest() != design["time_axis"]:
            raise ValueError("The reference timestamps changed during the experiment.")
    for name in files:
        run_json = dest / f"{name}_run.json"
        if not run_json.is_file():
            continue
        rec = json.loads(run_json.read_text(encoding="utf-8"))
        other = _accepted(dest / f"{name}_estimates.pickle") if name != "reference" else ref
        result = _match(ref, other, dims)
        expert = _match(manual, other, dims) if manual is not None else None
        spec = design["specs"][name]
        results.append({"variant": name, "min_corr": spec["min_corr"], "min_pnr": spec["min_pnr"],
                        "total": other["n_all"], "accepted": len(other["ids"]),
                        "matched": len(result["pairs"]), "new": len(result["new"]), "lost": len(result["lost"]),
                        "reference_retained_pct": round(100 * len(result["pairs"]) / max(1, len(ref["ids"])), 2),
                        "expert_kept_retained_pct": round(100 * len(expert["pairs"]) / max(1, len(manual["ids"])), 2)
                        if expert is not None else None,
                        "median_trace_r": round(result["median_trace_r"], 4),
                        "possible_splits": result["possible_splits"], "possible_merges": result["possible_merges"],
                        "fit_min": round(rec["fit_s"] / 60, 2), "peak_gib": rec["peak_commit_gb"]})
        for i, j, iou, corr in result["pairs"]:
            details.append({"variant": name, "kind": "matched", "reference_id": ref["ids"][i],
                            "variant_id": other["ids"][j], "iou": round(iou, 4), "trace_r": round(corr, 4)})
        for kind, data, key in (("new", other, "variant_id"), ("lost", ref, "reference_id")):
            for i in result[kind]:
                row = {"variant": name, "kind": kind, "reference_id": "", "variant_id": "",
                       "iou": "", "trace_r": ""}
                row[key] = data["ids"][i]
                details.append(row)
        if galleries:
            figures[name] = _gallery(dest, name, [("new", other, result["new"]), ("lost", ref, result["lost"])],
                                     video, times, dims)
    _write_csv(dest / "sensitivity.csv", results)
    if details:
        _write_csv(dest / "components.csv", details)
    by_pair = {(r["min_corr"], r["min_pnr"]): r for r in results if r["variant"] != "reference_repeat"}
    corrs = sorted({s["min_corr"] for s in design["specs"].values()})
    pnrs = sorted({s["min_pnr"] for s in design["specs"].values()})
    grid = ["<tr><th>min_corr / min_pnr</th>" + "".join(f"<th>{p:g}</th>" for p in pnrs) + "</tr>"]
    for c in corrs:
        cells = []
        for p in pnrs:
            row = by_pair.get((c, p))
            if row is None:
                cells.append("<td>Pending</td>")
                continue
            keep = row["reference_retained_pct"]
            cells.append(f'<td style="background:hsl({keep * 1.2:.1f} 45% 87%)">'
                         f'{keep:.1f}% retained<br>+{row["new"]} / -{row["lost"]}</td>')
        grid.append(f"<tr><th>{c:g}</th>{''.join(cells)}</tr>")
    columns = "".join(f"<th>{html.escape(k)}</th>" for k in results[0])
    table = "".join("<tr>" + "".join(f"<td>{html.escape(str(val))}</td>" for val in r.values()) + "</tr>"
                    for r in results)
    links = "".join(f'<li>{name}: ' + " ".join(f'<a href="{p}">{kind}</a>' for kind, p in paths) + "</li>"
                    for name, paths in figures.items() if paths)
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>LT1 CNMF-E threshold sensitivity</title>'
            '<style>body{font:16px system-ui;margin:2rem}table{border-collapse:collapse;margin:1rem 0}'
            'th,td{padding:.5rem;border:1px solid #ccd1db;text-align:right}th{background:#f3f4f7}</style>'
            f'<h1>{SESSION} · CNMF-E threshold sensitivity</h1>'
            f'<p>{len(results)} of {len(files)} runs. Retention compares CaImAn-accepted components with the '
            f'experimental reference. Matching uses footprint overlap (IoU ≥ {IOU_MIN}) with a 10 px centre limit. '
            'The manual reference column counts matches to previously retained components.</p>'
            '<p>New and lost counts describe spatial matches. Galleries support expert review of cell identity. '
            'The repeated centre estimates run-to-run variation.</p>'
            f'<table>{"".join(grid)}</table><table><tr>{columns}</tr>{table}</table>'
            f'<h2>Candidate galleries</h2><ul>{links}</ul>'
            '<p><a href="sensitivity.csv">Run results</a> · <a href="components.csv">Component matches</a></p></html>')
    fileio.write_atomic(dest / "index.html", lambda f: f.write(page))


def run(design, output):
    session = output / SESSION
    manifest = session / "design.json"
    frozen = json.loads(json.dumps(design))
    shape = design["shape"]
    if shutil.disk_usage(output.anchor).free < 5 * int(np.prod(shape)) + 12 * 2**30:
        raise OSError(f"Insufficient free space on {output.anchor}.")
    session.mkdir(parents=True, exist_ok=True)
    with fileio.file_lock(session / "sensitivity_run"):
        if manifest.is_file():
            if json.loads(manifest.read_text(encoding="utf-8")) != frozen:
                raise ValueError(f"{manifest}: the design or an input changed; use a new output folder.")
        else:
            fileio.write_atomic(manifest, lambda f: json.dump(frozen, f, indent=2))
        mmap = bench.prepare(SESSION)
        for name, spec in design["specs"].items():
            bench.run_variant(SESSION, name, spec, design["params"], mmap)
            report(session, design, galleries=False)
        report(session, design)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "report"))
    parser.add_argument("--series", type=Path, default=SERIES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    bench.SERIES = args.series.resolve()
    bench.WORK = args.output.resolve()
    if bench.WORK.is_relative_to(bench.SERIES):
        parser.error("The experiment output must be outside the input series.")
    if args.command == "report":
        session = bench.WORK / SESSION
        manifest = json.loads((session / "design.json").read_text(encoding="utf-8"))
        report(session, manifest)
        return
    design = plan()
    if args.command == "plan":
        print(json.dumps({"output": str(bench.WORK / SESSION), **design}, indent=2))
    else:
        run(design, bench.WORK)


if __name__ == "__main__":
    main()
