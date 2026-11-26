"""Reconcile the two audited partitions against retained training targets and draw the map."""

import json
import argparse
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import fontManager
import numpy as np
import pandas as pd

from slip_passages import (
    ARMS,
    GATES,
    audit,
    collect_visits,
    contains,
    load_map,
    topixels,
)

DAYS = ["2025-04-08", "2025-04-12"]


def draw_map(repo, stage, output, tracks, ledger):
    zones, outline, background, ref, transform, _ = load_map(repo)
    names = {f.name for f in fontManager.ttflist}
    plt.rcParams.update(
        {
            "font.family": next(
                (
                    f
                    for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
                    if f in names
                ),
                "sans-serif",
            ),
            "axes.unicode_minus": False,
            "savefig.facecolor": "white",
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 6.5), gridspec_kw={"width_ratios": [1.08, 1]}
    )
    fig.subplots_adjust(left=0.035, right=0.975, top=0.795, bottom=0.195, wspace=0.065)
    colors = ["#006d77", "#973d75"]
    for ax in [left, right]:
        ax.imshow(background, alpha=0.55, interpolation="bilinear")
        ax.plot(
            *topixels(*outline.T, ref, transform),
            color="#6945a4",
            lw=1.7,
            ls=(0, (5, 3)),
        )
        ax.set_aspect("equal")
        ax.set_axis_off()
    for day, color in zip(DAYS, colors):
        for _, g in tracks.loc[tracks.date.eq(day)].groupby("object_id"):
            left.plot(g.map_x, g.map_y, color=color, alpha=0.77, lw=1.55)
    for k, (x, lo, hi) in enumerate(GATES, 1):
        left.plot([x, x], [lo, hi], lw=2.5, color="#e28a15")
        left.text(
            x,
            lo - 5,
            str(k),
            ha="center",
            va="bottom",
            weight="bold",
            fontsize=11,
            color="#884502",
        )
    left.annotate(
        "向西驶出",
        xy=(245, 241),
        xytext=(309, 188),
        fontsize=11,
        ha="right",
        arrowprops={"arrowstyle": "->", "color": "#243844"},
        color="#243844",
    )
    left.set(xlim=(185, 737), ylim=(399, 40))
    example = 293951634
    paths = json.loads((stage / (DAYS[0] + "_whole_paths.json")).read_text())
    for p in next(v["parts"] for v in paths if v["id"] == example):
        v = np.array(p)
        right.plot(*v.T, color="#3258a3", lw=2)
    g = tracks.loc[tracks.object_id.eq(example)]
    right.plot(g.map_x, g.map_y, color=colors[0], lw=3)
    for key, label, where in [
        ("west_in", "西进口 · 首次计数", (205, 502)),
        ("north_out", "北出口", (771, 340)),
    ]:
        xx, yy = topixels(*zones[key][:-1].T, ref, transform)
        right.annotate(
            label,
            xy=(xx.mean(), yy.mean()),
            xytext=where,
            ha="center",
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.94, edgecolor="none", pad=2.5),
            arrowprops={"arrowstyle": "->", "color": "#222"},
        )
    right.set(xlim=(145, 844), ylim=(660, 68))
    left.set_title("西北角放大  |  两天确认的支路轨迹", loc="left", fontsize=13, pad=10)
    right.set_title("单车核对  |  ID 293951634", loc="left", fontsize=13, pad=10)
    fig.text(
        0.04,
        0.943,
        "萨尔茨堡路口  /  西北角渠化右转",
        fontsize=22,
        weight="bold",
        color="#172d34",
    )
    fig.text(
        0.04,
        0.883,
        "左图用连续轨迹判定走哪条路。右图显示同一 ID 先走支路，之后才命中西进口。",
        fontsize=12,
        color="#41595d",
    )
    n = [int(ledger.date.eq(day).sum()) for day in DAYS]
    keys = [
        (colors[0], f"4 月 8 日（{n[0]} 条）", "-"),
        (colors[1], f"4 月 12 日（{n[1]} 条）", "-"),
        ("#e28a15", "三条支路检测线", "-"),
        ("#6945a4", "数据发布筛选边界", "--"),
        ("#3258a3", "示例 ID 的其余轨迹", "-"),
    ]
    fig.legend(
        [Line2D([0], [0], color=c, lw=2.5, ls=ls) for c, _, ls in keys],
        [v for _, v, _ in keys],
        loc="lower left",
        bbox_to_anchor=(0.034, 0.088),
        ncol=5,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.04,
        0.052,
        "底图与轨迹：Steinmaßl、Rehrl、Vornberger，SIT-PET v1.1（CC BY 4.0）。叠加轨迹、检测线及标注；绿块为进口，红块为出口。",
        fontsize=9,
        color="#526368",
    )
    fig.savefig(output / "nw_slip_map.png", dpi=185)
    plt.close(fig)


def write_report(repo, src, out):
    training = pd.read_csv(
        repo / "data/training/sitpet_asof_v1/y_train.csv.gz",
        parse_dates=["origin_timestamp_utc"],
    ).set_index("origin_timestamp_utc")
    zones, *_ = load_map(repo)
    all_rows = []
    all_points = []
    comparisons = []
    reviews = []
    for day in DAYS:
        day_ids = pd.read_csv(src / (day + "_ids.csv.gz"))
        valid = day_ids.loc[
            day_ids.is_reference_vehicle & day_ids.first_in_ms.notna()
        ].copy()
        valid["bin"] = pd.to_datetime(valid.first_in_ms, unit="ms", utc=True).dt.floor(
            "15min"
        )
        counts = valid.groupby(["bin", "first_in"]).size()
        for origin, row in training.loc[day].iterrows():
            for arm in ARMS:
                comparisons.append(
                    {
                        "origin_timestamp_utc": origin,
                        "arm": arm,
                        "raw_recount": counts.get((origin, arm), 0),
                        "y_train": row[arm + "_target_first_touch"],
                    }
                )
        visits = pd.read_csv(src / (day + "_visits.csv"))
        reviews.append(
            visits.loc[
                visits.observed_gate_count.eq(3)
                & ~visits.path_evidence.eq("three_gates")
            ]
        )
        ledger = visits.loc[
            visits.path_evidence.isin(["three_gates", "partial_interior"])
        ].copy()
        points = pd.read_csv(src / (day + "_segments.csv"))
        all_points.append(points)
        for record in ledger.to_dict("records"):
            oid = record["object_id"]
            core = points.loc[points.object_id.eq(oid)].copy()
            core = core.loc[
                pd.to_datetime(core.timestamp_ms, unit="ms", utc=True).between(
                    pd.Timestamp(record["core_start_utc"]),
                    pd.Timestamp(record["core_end_utc"]),
                )
            ]
            for kind in ("in", "out"):
                record["three_gate_core_" + kind] = "|".join(
                    arm
                    for arm in ARMS
                    if contains(
                        core.lon_deg, core.lat_deg, zones[arm + "_" + kind]
                    ).any()
                )
            origin = pd.to_datetime(record["first_in_utc"], utc=True).floor("15min")
            eligible = bool(record["whole_id_majority_vehicle"] and pd.notna(origin))
            used = eligible and origin in training.index
            record.update(
                reference_entry_counted=eligible,
                training_origin_utc=origin,
                counted_in_B_y_train=used,
                counted_in_y_during_extended_pass=bool(
                    used and record["first_in_relative_to_pass"] == "during_pass"
                ),
                result=(
                    "counted_" + record["first_in"]
                    if used
                    else "window_absent"
                    if eligible
                    else "whole_track_class_filter"
                    if not record["whole_id_majority_vehicle"]
                    else "no_inbound_hit"
                ),
            )
            all_rows.append(record)
    ledger = pd.DataFrame(all_rows)
    pts = pd.concat(all_points)
    cells = pd.DataFrame(comparisons)
    cells["difference"] = cells.raw_recount - cells.y_train
    ledger.to_csv(out / "vehicle_ledger.csv", index=False, encoding="utf-8-sig")
    pts.to_csv(out / "pass_points.csv.gz", index=False)
    cells.to_csv(out / "training_label_check.csv", index=False)
    pd.concat(reviews).to_csv(out / "class_review.csv", index=False)
    print(ledger.groupby(["date", "result"]).size().to_string())
    print("unequal cells", cells.loc[cells.difference.ne(0)].to_string(index=False))
    print(
        "core hits",
        ledger[["three_gate_core_in", "three_gate_core_out"]]
        .value_counts()
        .to_string(),
    )
    print("excluded", pd.concat(reviews).shape)
    if cells.difference.ne(0).any():
        raise ValueError("Raw training counts do not match the published labels")
    draw_map(repo, src, out, pts, ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Folder containing the April 8 and 12 source partitions",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for the tables and map",
    )
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    raw = args.raw_dir.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "cache"
        product = Path(temporary) / "results"
        product.mkdir()
        for day in DAYS:
            audit(raw / f"tracks_{day}.csv.gz", repo, stage)
            collect_visits(repo, raw, stage, day)
        write_report(repo, stage, product)
        product.rename(output)


if __name__ == "__main__":
    main()
