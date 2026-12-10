"""Render a fresh blinded contact sheet and compare frozen AI visual judgments."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd

from experiment.turn_classification.prepare_review import geometry, write_rows
from experiment.turn_classification.sample import ARMS, RESULTS, ROOT, TURNS, file_sha, write_json

ALIAS_SEED = 20261210
JUDGMENT_CODES = {
    "X": "no observed destination/track stops before clear outlet",
    "D": "gap or displacement prevents following an unambiguous route",
    "O": "origin and/or movement ambiguous in the available observations",
    "P": "path appears outside the main junction or channelized",
}


def render(work, points_dir, geo):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    work.mkdir(parents=True, exist_ok=False)
    points = sorted(points_dir.glob("TC*.csv"))
    if len(points) != 200:
        raise ValueError("Expected the original 200 scrubbed point tables")
    random.Random(ALIAS_SEED).shuffle(points)
    aliases = [{"blind_id": f"V{i:03d}", "sample_id": p.stem, "point_table_sha256": file_sha(p)}
               for i, p in enumerate(points, 1)]
    write_rows(work / "blind_key.csv", aliases, tuple(aliases[0]))

    zones, _, _ = geometry(geo)
    centre = {name: poly[:-1].mean(axis=0) for name, poly in zones.items()}
    # Rotate the map so the project's North-South approach axis is vertical.
    # This changes the view only. No path or event is labelled here.
    up = (centre["north_in"] + centre["north_out"]) - (centre["south_in"] + centre["south_out"])
    up = up / np.linalg.norm(up)
    rotation = np.array([[up[1], up[0]], [-up[0], up[1]]])
    zones = {key: polygon @ rotation for key, polygon in zones.items()}
    xy_map = np.concatenate(list(zones.values()))
    for page, first in enumerate(range(0, len(points), 12), 1):
        fig = Figure(figsize=(16, 10.6))
        FigureCanvasAgg(fig)
        axes = fig.subplots(3, 4).ravel()
        for j, ax in enumerate(axes):
            index = first + j
            ax.set_xticks([])
            ax.set_yticks([])
            if index >= len(points):
                ax.set_axis_off()
                continue
            frame = pd.read_csv(points[index])
            xy = frame[["east_m", "north_m"]].to_numpy() @ rotation
            valid = np.isfinite(xy).all(axis=1)
            valid_edge = valid[:-1] & valid[1:]
            elapsed = frame.elapsed_ms.to_numpy() / 1000
            stable = frame.tracking_status.eq("TRACKING").to_numpy() & valid
            for k, poly in zones.items():
                is_in, is_out = k.endswith("_in"), k.endswith("_out")
                color = "#0077a3" if is_in else "#c65818" if is_out else "#acb5bd"
                ax.fill(*poly.T, color=color, alpha=0.10)
                ax.plot(*poly.T, color=color, lw=0.85, alpha=0.82)
                if is_in or is_out:
                    label = k[0].upper() + (" in" if is_in else " out")
                    ax.text(*poly[:-1].mean(axis=0), label, fontsize=7.0, color=color,
                            ha="center", va="center", alpha=0.93)
            if valid.any():
                edges = np.stack([xy[:-1], xy[1:]], axis=1)
                jump = np.linalg.norm(np.diff(xy, axis=0), axis=1)
                lag = np.diff(elapsed)
                cut = (lag > 1.0) | ((jump > 6) & (lag < 0.30))
                normal = valid_edge & ~cut
                line = LineCollection(edges[normal], cmap="viridis", lw=2.1, zorder=4)
                line.set_array(elapsed[1:][normal])
                line.set_clim(0, max(float(elapsed[-1]), 0.1))
                ax.add_collection(line)
                ax.add_collection(LineCollection(edges[valid_edge & cut], colors="#db222a",
                                                 linestyles="dashed", lw=1.5, alpha=0.85, zorder=5))
                ids = np.flatnonzero(stable)
                if not len(ids):
                    ids = np.flatnonzero(valid)
                ax.scatter(*xy[ids[0]], s=33, facecolors="white", edgecolors="#12213b", zorder=7)
                ax.scatter(*xy[ids[-1]], s=35, marker="s", c="#142849", zorder=7)
                out = stable & frame.geometry_out_hits.notna().to_numpy()
                if out.any():
                    ax.scatter(*xy[out].T, s=9, color="#ff8d20", zorder=6)
            central = xy[valid & (np.abs(xy).max(axis=1) <= 58)]
            shown = np.vstack([xy_map, central])
            lower, upper = shown.min(axis=0) - 3, shown.max(axis=0) + 3
            midpoint = (lower + upper) / 2
            width = max(max(upper - lower), 50) / 2
            ax.set(xlim=(midpoint[0] - width, midpoint[0] + width),
                   ylim=(midpoint[1] - width, midpoint[1] + width), aspect="equal")
            ax.set_title(aliases[index]["blind_id"], fontsize=14, fontweight="bold", loc="left", pad=1)
        fig.subplots_adjust(wspace=0.05, hspace=0.13, left=0.012, right=0.988, top=0.976, bottom=0.012)
        fig.savefig(work / f"sheet_{page:02d}.png", dpi=112, facecolor="white")
    print(f"Blind sheets: {work} ({len(points)} tracks)")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def freeze(work, decisions, target):
    aliases = {row["blind_id"] for row in read_csv(work / "blind_key.csv")}
    result = []
    for line in decisions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sid, entry, observation = line.split()
        if sid not in aliases or entry not in "NESW?" or len(entry) != 1:
            raise ValueError(f"Invalid sample or inlet: {line}")
        if observation not in "NESW" and observation not in JUDGMENT_CODES:
            raise ValueError(f"Invalid visual observation: {line}")
        if observation in "NESW" and (len(observation) != 1 or entry == "?"):
            raise ValueError(f"An observed exit requires a determinate inlet: {line}")
        if observation in "NESW":
            order = "NESW"
            turn = ("u_turn", "left", "straight", "right")[(order.index(observation) - order.index(entry)) % 4]
            reason = "visible inlet, path and destination"
        else:
            turn, reason = "uncertain", JUDGMENT_CODES[observation]
        full = {"N": "north", "E": "east", "S": "south", "W": "west", "?": ""}
        result.append({"blind_id": sid, "visual_inlet": full[entry], "visual_outlet": full.get(observation, ""),
                       "visual_turn": turn, "visual_evidence_code": observation, "visual_note": reason})
    actual = [p["blind_id"] for p in result]
    if len(actual) != len(set(actual)) or set(actual) != aliases:
        raise ValueError(f"Judgments must cover every blind image exactly once: missing {sorted(aliases - set(actual))}")
    target.mkdir(parents=True, exist_ok=True)
    output = target / "blind_judgments.csv"
    write_rows(output, sorted(result, key=lambda row: row["blind_id"]), tuple(result[0]))
    digest = file_sha(output)
    (target / "blind_judgments.sha256").write_text(digest + "\n", encoding="ascii")
    write_json(target / "freeze_receipt.json", {
        "judgment_sha256": digest,
        "blind_key_sha256": file_sha(work / "blind_key.csv"),
        "sheets_sha256": {p.name: file_sha(p) for p in sorted(work.glob("sheet_*.png"))},
        "alias_seed": ALIAS_SEED,
    })
    print(f"Frozen {len(result)} AI visual judgments, SHA-256 {digest}")


def stats(items):
    statuses = Counter(x["comparison_status"] for x in items)
    paired = statuses["agree"] + statuses["disagree"]
    return {"n": len(items), "agree": statuses["agree"], "disagree": statuses["disagree"],
            "visual_uncertain": statuses["visual_uncertain"], "algorithm_unknown_visual_determinate":
                statuses["algorithm_unknown_visual_determinate"],
            "comparable": paired, "agreement_on_comparable": statuses["agree"] / paired if paired else None}


def compare(work, manifest, target):
    path = target / "blind_judgments.csv"
    if file_sha(path) != (target / "blind_judgments.sha256").read_text(encoding="ascii").strip():
        raise ValueError("The frozen judgment hash does not match")
    receipt = json.loads((target / "freeze_receipt.json").read_text(encoding="utf-8"))
    if file_sha(work / "blind_key.csv") != receipt["blind_key_sha256"] or file_sha(path) != receipt["judgment_sha256"]:
        raise ValueError("The blinded mapping or judgments changed after freezing")
    sampling = json.loads((manifest.parent / "sampling.json").read_text(encoding="utf-8"))
    if file_sha(manifest) != sampling["sample_manifest_sha256"]:
        raise ValueError("The private snapshot has changed since it was sampled")
    key = {r["blind_id"]: r["sample_id"] for r in read_csv(work / "blind_key.csv")}
    algo = {r["sample_id"]: r for r in read_csv(manifest)}
    visual = {r["blind_id"]: r for r in read_csv(path)}
    if len(key) != 200 or set(key) != set(visual) or set(key.values()) != set(algo):
        raise ValueError("Inconsistent blind IDs or cohort")
    joined = []
    for bid, row in visual.items():
        a = algo[key[bid]]
        turn, visual_turn = a["algorithm_turn"], row["visual_turn"]
        if visual_turn == "uncertain":
            status = "visual_uncertain"
        elif turn == "unknown":
            status = "algorithm_unknown_visual_determinate"
        else:
            status = "agree" if (turn, a["algorithm_inlet"]) == (visual_turn, row["visual_inlet"]) else "disagree"
        joined.append({**row, "sample_id": a["sample_id"], "object_id": a["object_id"],
                       "source_day_utc": a["source_day_utc"],
                       "algorithm_inlet": a["algorithm_inlet"], "algorithm_turn": turn,
                       "algorithm_status": a["status"], "sample_group": a["sample_group"],
                       "comparison_status": status,
                       "turn_only_match": str(turn == visual_turn) if status in ("agree", "disagree") else ""})
    write_rows(target / "comparison.csv", joined, tuple(joined[0]))
    summary = {
        "status": "ai_visual_review_complete",
        "source_ref": sampling["source_ref"],
        "original_sample_manifest_sha256": sampling["sample_manifest_sha256"],
        "blind_judgments_sha256": file_sha(path),
        "total": stats(joined),
        "by_algorithm_inlet": {arm: stats([r for r in joined if r["algorithm_inlet"] == arm]) for arm in ARMS},
        "by_sample_group": {group: stats([r for r in joined if r["sample_group"] == group])
                            for group in sorted({r["sample_group"] for r in joined})},
        "by_visual_turn": dict(Counter(r["visual_turn"] for r in joined)),
        "uncertain_reasons": dict(Counter(r["visual_evidence_code"] for r in joined
                                          if r["visual_turn"] == "uncertain")),
        "turn_only_comparable": sum(r["turn_only_match"] != "" for r in joined),
        "turn_only_agreed": sum(r["turn_only_match"] == "True" for r in joined),
        "confusion_3x3_rows_visual_columns_algorithm": {
            a: {b: sum(r["visual_turn"] == a and r["algorithm_turn"] == b for r in joined)
                for b in TURNS} for a in TURNS},
        "disagreement_blind_ids": [r["blind_id"] for r in joined if r["comparison_status"] == "disagree"],
        "uncertain_blind_ids": [r["blind_id"] for r in joined if r["comparison_status"] == "visual_uncertain"],
        "algorithm_unknown_visual_determinate_blind_ids": [
            r["blind_id"] for r in joined if r["comparison_status"] == "algorithm_unknown_visual_determinate"
        ],
        "published_label_coverage": sampling["published_classification_coverage"],
        "scope": "AI visual judgments from the same released raw trajectories, nonrepresentative sample; no human or video labels.",
    }
    write_json(target / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "freeze", "compare"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--points", type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--results", type=Path, default=RESULTS / "ai_visual")
    parser.add_argument("--manifest", type=Path, default=RESULTS / "sample_manifest.csv")
    args = parser.parse_args()
    if args.stage == "render":
        if args.points is None:
            parser.error("render requires --points")
        render(args.work, args.points, ROOT / "data/preprocessing/raw_reference/movement_relation_geofences.geojson")
    elif args.stage == "freeze":
        if args.decisions is None:
            parser.error("freeze requires --decisions")
        freeze(args.work, args.decisions, args.results)
    else:
        compare(args.work, args.manifest, args.results)


if __name__ == "__main__":
    main()

