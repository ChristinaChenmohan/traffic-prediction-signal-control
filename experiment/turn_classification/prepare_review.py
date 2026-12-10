"""Build reviewer-only evidence from hash-verified raw tracking partitions."""

import argparse
from collections import defaultdict
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import html
import io
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from experiment.turn_classification.sample import RESULTS, ROOT, file_sha

REVIEW_FIELDS = ("sample_id", "sample_set", "evidence_status", "reviewer_id", "vehicle", "inlet", "turn",
                 "entry_evidence", "exit_evidence", "confidence", "rationale", "notes")
RAW_FIELDS = ("timestamp_ms", "lon_deg", "lat_deg", "heading_deg", "speed_ms", "length_m",
              "width_m", "height_m", "tracking_status", "det_points_count")
READY = "ready"
READ_BYTES = 4 * 1024 * 1024


def write_rows(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def extract_tracks(source, ids):
    """Scan sorted gzip blocks, parsing rows only where a sampled ID can occur."""
    if not ids:
        return {}
    ordered = sorted(ids)
    matches = re.compile(
        rb"(?m)^(" + b"|".join(str(i).encode("ascii") for i in ordered) + rb"),[^\r\n]*"
    )
    found = defaultdict(list)
    with gzip.open(source, "rb") as stream:
        header = stream.readline().decode("utf-8-sig")
        if not set((*RAW_FIELDS, "object_id")).issubset(header.strip().split(",")):
            raise ValueError(f"Missing raw columns in {source.name}")
        carry = b""
        previous = None
        while True:
            block = stream.read(READ_BYTES)
            if not block and not carry:
                break
            data = carry + block
            if block:
                if b"\n" not in data:
                    carry = data
                    continue
                data, carry = data.rsplit(b"\n", 1)
            else:
                carry = b""
            data = data.rstrip(b"\r\n")
            if not data:
                continue
            first = int(data.split(b",", 1)[0])
            last = int(data.rsplit(b"\n", 1)[-1].split(b",", 1)[0])
            if first > last or (previous is not None and first < previous):
                raise ValueError(f"Object IDs are out of order in {source.name}")
            previous = last
            pos = bisect_left(ordered, first)
            if pos == len(ordered):
                break
            if ordered[pos] <= last:
                for match in matches.finditer(data):
                    found[int(match[1])].append(match[0])
    tracks = {}
    for oid, lines in found.items():
        text = header + "\n".join(line.decode("utf-8") for line in lines)
        parsed = list(csv.DictReader(io.StringIO(text)))
        tracks[oid] = [{k: row[k] for k in RAW_FIELDS} for row in parsed]
    return tracks


def read_day(name, entries, paths, source_info, cache):
    rule = source_info[name]
    ids = {int(row.object_id) for row in entries}
    existing = [folder / name for folder in paths if (folder / name).is_file()]
    if not existing:
        return name, "raw_partition_missing", {}, ""
    cached = cache / (name + ".json")
    stamp = rule["sha256"]
    if not rule["size_bytes"] or not stamp:
        raise ValueError(f"Invalid source index for {name}")
    if cached.is_file():
        prior = json.loads(cached.read_text(encoding="utf-8"))
        if prior["sha256"] == stamp and set(prior["sampled_ids"]) == ids and prior["version"] == 1:
            return name, READY, {int(k): v for k, v in prior["tracks"].items()}, stamp
    source = next((p for p in existing
                   if p.stat().st_size == rule["size_bytes"] and file_sha(p) == stamp), None)
    if source is None:
        return name, "raw_hash_mismatch", {}, ""
    try:
        tracks = extract_tracks(source, ids)
    except (OSError, ValueError) as exc:
        return name, "raw_extraction_error", {}, str(exc)
    cached.write_text(json.dumps({"version": 1, "sha256": stamp, "sampled_ids": sorted(ids),
                                 "tracks": tracks}, separators=(",", ":")), encoding="utf-8")
    return name, READY, tracks, stamp


def geometry(path):
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    zones = {f["properties"]["name"]: np.array(f["geometry"]["coordinates"][0])
             for f in obj["features"]}
    centre = np.concatenate(list(zones.values())).mean(axis=0)
    scale = np.array([111_320 * np.cos(np.radians(centre[1])), 111_320])
    return {name: (p - centre) * scale for name, p in zones.items()}, centre, scale


def point_table(rows, reference):
    zones, centre, scale = reference
    points = pd.DataFrame(rows).sort_values("timestamp_ms", key=lambda col: col.astype("int64"), kind="stable")
    time = points.pop("timestamp_ms").astype("int64")
    points.insert(0, "elapsed_ms", time - time.iloc[0])
    numeric = ("lon_deg", "lat_deg", "heading_deg", "speed_ms", "length_m", "width_m", "height_m")
    for col in numeric:
        points[col] = pd.to_numeric(points[col], errors="coerce")
    xy = (points[["lon_deg", "lat_deg"]].to_numpy() - centre) * scale
    points["east_m"], points["north_m"] = xy[:, 0], xy[:, 1]
    points["gap_ms"] = points.elapsed_ms.diff()
    points["step_m"] = np.r_[np.nan, np.linalg.norm(np.diff(xy, axis=0), axis=1)]
    from matplotlib.path import Path as Polygon

    for role in ("in", "out"):
        hits = [""] * len(points)
        for name, poly in zones.items():
            if name.endswith("_" + role):
                hit = Polygon(poly).contains_points(xy)
                for i in np.flatnonzero(hit):
                    hits[i] += ("," if hits[i] else "") + name
        points[f"geometry_{role}_hits"] = hits
    return points.reset_index(drop=True)


def draw_evidence(points, reference, sample_id, target):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    zones, _, _ = reference
    fig = Figure(figsize=(10.4, 6.5), layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.25, 1))
    ax = fig.add_subplot(grid[:, 0])
    g = fig.add_subplot(grid[0, 1])
    d = fig.add_subplot(grid[1, 1], sharex=g)
    fig.suptitle(f"{sample_id} | raw trajectory evidence", fontsize=15, fontweight="bold")
    colors = {"in": "#176387", "out": "#9d561b", "zebra": "#a0a7ad"}
    for label, poly in zones.items():
        role = "zebra" if label.startswith("zebra") else label.split("_")[-1]
        ax.fill(*poly.T, color=colors[role], alpha=0.12)
        ax.plot(*poly.T, color=colors[role], lw=1.0, alpha=0.6)
        if role != "zebra":
            ax.text(*poly[:-1].mean(axis=0), label.replace("_", " "), fontsize=7,
                    color=colors[role], ha="center", va="center")
    xy = points[["east_m", "north_m"]].to_numpy()
    time = points.elapsed_ms.to_numpy() / 1000
    finite = np.isfinite(xy).all(axis=1)
    if finite.any():
        edges = np.stack([xy[:-1], xy[1:]], axis=1)
        gaps = points.gap_ms.to_numpy()[1:]
        connected = finite[:-1] & finite[1:]
        ordinary = connected & (gaps <= 1000)
        path = LineCollection(edges[ordinary], cmap="viridis", lw=2, zorder=4)
        path.set_array(time[1:][ordinary])
        path.set_clim(0, max(float(time[-1]), 0.01))
        ax.add_collection(path)
        if ordinary.any():
            fig.colorbar(path, ax=ax, label="Elapsed seconds", shrink=0.60, aspect=14, pad=0.02)
        ax.add_collection(LineCollection(edges[connected & ~ordinary], colors="#b04a42",
                                         linestyles="dashed", lw=1.5, zorder=4))
        xy_valid = xy[finite]
        ax.scatter(*xy_valid[0], marker="o", facecolors="white", edgecolors="#0c2235", zorder=7,
                   s=48, label="First observed point")
        ax.scatter(*xy_valid[-1], marker="s", c="#11365a", zorder=7, s=32, label="Last observed point")
        if (inlet := np.flatnonzero(points.geometry_in_hits.ne("") & finite)).size:
            ax.scatter(*xy[inlet[0]], marker="D", facecolors="none", edgecolors="#7300ac", zorder=8,
                       s=70, linewidths=1.25, label="First inlet-zone hit")
        marked = np.flatnonzero(points.geometry_out_hits.ne("") & finite)
        if marked.size:
            ax.scatter(*xy[marked].T, s=10, color="#9d561b", alpha=0.8, zorder=6, label="Outlet-zone points")
        arrows = np.flatnonzero(ordinary)
        if len(arrows):
            for i in arrows[np.linspace(0, len(arrows) - 1, min(5, len(arrows)), dtype=int)]:
                step = xy[min(i + 4, len(xy) - 1)] - xy[i]
                magnitude = np.linalg.norm(step)
                if np.isfinite(magnitude) and magnitude > 0.05:
                    delta = 2.5 * step / magnitude
                    ax.annotate("", xy=xy[i] + delta, xytext=xy[i],
                                arrowprops={"arrowstyle": "-|>", "color": "#153d45", "lw": 1.3}, zorder=6)
        ax.legend(loc="best", fontsize=7, framealpha=0.92)
    outline = np.concatenate(list(zones.values()))
    corners = np.vstack([outline, xy[finite & (np.abs(xy).max(axis=1) < 120)]])
    ax.set(xlim=(corners[:, 0].min() - 5, corners[:, 0].max() + 5),
           ylim=(corners[:, 1].min() - 5, corners[:, 1].max() + 5),
           aspect="equal", xlabel="East (m)", ylabel="North (m)",
           title="Path through junction and observation zones")
    ax.grid(alpha=0.16)
    nontracking = points.tracking_status.ne("TRACKING").to_numpy()
    for axis, column, ylabel in ((g, "gap_ms", "Time gap (ms)"), (d, "step_m", "Point-to-point distance (m)")):
        axis.plot(time, points[column], ".-", ms=2.5, color="#285e75", lw=0.9)
        if nontracking.any():
            axis.scatter(time[nontracking], points.loc[nontracking, column], c="#b04a42", marker="x",
                         s=18, label="Status other than TRACKING")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.2)
    g.axhline(1000, color="#b04a42", linestyle=":", lw=0.85, label="1 second")
    g.legend(loc="best", fontsize=7)
    d.set_xlabel("Elapsed seconds")
    fig.savefig(target, dpi=100)


def review_index(output, evidence):
    rows = []
    for item in evidence:
        sid = item["sample_id"]
        if item["plot"]:
            links = f'<a href="{item["plot"]}">Plot</a> · <a href="{item["points"]}">Point table</a>'
        else:
            links = "Local evidence unavailable"
        rows.append(f"<tr><td>{sid}</td><td>{html.escape(item['evidence_status'])}</td>"
                    f"<td>{item['point_count']}</td><td>{links}</td></tr>")
    (output / "index.html").write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Blind trajectory review</title><style>"
        "body{font:16px system-ui;margin:32px auto;max-width:780px;padding:0 18px;color:#173047}"
        "table{width:100%;border-collapse:collapse}th,td{border-bottom:1px solid #d8e1e7;text-align:left;padding:8px}"
        "a{color:#06466d}</style><h1>Blind trajectory review</h1>"
        "<p>Use the plot and point observations for each ID, then fill a private copy of the "
        "<a href='review_template.csv'>review form</a>. Mark the vehicle or turn uncertain if evidence is missing. "
        "Zone hits are geometric guides. A point in an outlet polygon alone is insufficient to establish a turn.</p>"
        "<p>Blue outlines show inlets. Orange outlines show outlets. Faint gray areas are crosswalks. "
        "Dashed links mark gaps over one second. The point table includes speed, dimensions, status and time gaps.</p>"
        "<table><thead><tr><th>Sample</th><th>Evidence</th><th>Points</th><th>Files</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table></html>\n",
        encoding="utf-8",
    )


def prepare(manifest, source_index, geo_path, raw_dirs, output, cache, evidence_path, template, workers):
    cases = pd.read_csv(manifest, dtype={"sample_id": str, "source_partition": str})
    sample_set = "TC-" + file_sha(manifest)[:16]
    if not cases.sample_id.str.fullmatch(r"TC[0-9]+").all() or not cases.sample_id.is_unique:
        raise ValueError("Invalid blind sample IDs")
    if not cases.object_id.is_unique:
        raise ValueError("Repeated track in manifest")
    entries = {name: list(group.itertuples(index=False))
               for name, group in cases.groupby("source_partition", sort=True)}
    src = {d["name"]: d for d in json.loads(source_index.read_text(encoding="utf-8-sig"))}
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=False)
    (output / "plots").mkdir()
    (output / "points").mkdir()
    state = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(read_day, name, rows, raw_dirs, src, cache) for name, rows in entries.items()]
        for i, task in enumerate(as_completed(jobs), 1):
            name, status, tracks, identity = task.result()
            state[name] = (status, tracks, identity)
            if i % 10 == 0 or i == len(jobs):
                print(f"Raw partitions checked: {i}/{len(jobs)}", flush=True)
    reference = geometry(geo_path)
    evidence = []
    provenance = []
    for sample in cases.itertuples(index=False):
        status, selected, identity = state[sample.source_partition]
        raw = selected.get(sample.object_id)
        sid = sample.sample_id
        plot = points = ""
        n = stable = 0
        if raw:
            table = point_table(raw, reference)
            n = len(table)
            stable = int(table.tracking_status.eq("TRACKING").sum())
            if stable != int(sample.tracking_points):
                status = "tracking_count_mismatch"
            elif not np.isfinite(table[["east_m", "north_m"]]).all(axis=1).any():
                status = "no_valid_positions"
            plot, points = f"plots/{sid}.png", f"points/{sid}.csv"
            table.to_csv(output / points, index=False, lineterminator="\n")
            draw_evidence(table, reference, sid, output / plot)
        elif status == READY:
            status = "object_missing_from_verified_partition"
        evidence.append({"sample_id": sid, "evidence_status": status, "point_count": n,
                         "tracking_point_count": stable, "plot": plot, "points": points})
        provenance.append({"sample_id": sid, "sample_set": sample_set, "evidence_status": status, "raw_sha256": identity
                           if len(identity) == 64 else "", "diagnostic": identity if len(identity) != 64 else "",
                           "raw_point_count": n, "tracking_point_count": stable})
    blind_form = [{**dict.fromkeys(REVIEW_FIELDS, ""), "sample_id": row["sample_id"], "sample_set": sample_set,
                   "evidence_status": row["evidence_status"]} for row in evidence]
    write_rows(template, blind_form, REVIEW_FIELDS)
    write_rows(output / "review_template.csv", blind_form, REVIEW_FIELDS)
    write_rows(output / "blind_index.csv", evidence, tuple(evidence[0]))
    write_rows(evidence_path, provenance, tuple(provenance[0]))
    review_index(output, evidence)
    archive = output.with_name(output.name + ".zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(output))
    print(f"Blind review bundle: {archive}")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--raw-dir", action="append", type=Path, default=[])
    parser.add_argument("--reference", type=Path, default=ROOT / "data/preprocessing/raw_reference")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Verified track cache under runs/ (defaults to WORK/cache)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    prepare(args.results / "sample_manifest.csv", args.reference / "raw_tracks_index.json",
            args.reference / "movement_relation_geofences.geojson", args.raw_dir, args.work / "blind",
            args.cache or args.work / "cache", args.results / "evidence_manifest.csv",
            args.results / "review_template.csv", args.workers)


if __name__ == "__main__":
    main()

