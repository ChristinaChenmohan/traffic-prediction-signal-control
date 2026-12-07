"""Apply verified patches to separate monthly ledgers and recount the 12 flows."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import pandas as pd

from review_turn_repairs import METHODS
from zipfile import ZipFile


ARMS = ["north", "east", "south", "west"]
TURNS = ["left", "straight", "right"]
FLOW = [f"{arm}_{turn}" for arm in ARMS for turn in TURNS]
TIME_FIELDS = [
    "first_in_ms",
    "first_out_ms",
    "outlet_confirmed_at_ms",
    "track_start_ms",
    "track_end_ms",
    "movement_available_at_ms_assumed",
]
STAMP = "entry_bin_utc"


def file_info(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def update_month(source, staging, month, patch):
    prev = source / month
    out = staging / month
    out.mkdir()
    events = pd.read_csv(prev / "vehicle_turns.csv.gz", dtype={c: "Int64" for c in TIME_FIELDS})
    events = events.set_index("object_id", drop=False)
    assert events.index.is_unique
    patch = patch.set_index("object_id")
    before = events.loc[patch.index]
    assert before.turn.eq("unknown").all()
    assert before.status.eq("no_continuous_outlet").all()
    assert before.first_in_ms.equals(patch.first_in_ms)
    assert before.source_day_utc.equals(patch.source_day_utc)
    assert before.entry_arm.equals(patch.entry_arm)
    assert events.entry_date_utc.str.startswith(month).all()
    assert (patch.movement_available_at_ms_assumed == before.track_end_ms + 200).all()
    inferred = patch.repair_method.eq(METHODS[0])
    assert (patch.loc[inferred, "repair_evidence_at_ms"] == before.loc[inferred, "track_end_ms"]).all()
    assert (
        patch.loc[~inferred, "repair_evidence_at_ms"] == patch.loc[~inferred, "outlet_confirmed_at_ms"]
    ).all()
    for col in (
        "exit_arm",
        "turn",
        "first_out_ms",
        "outlet_confirmed_at_ms",
        "movement_available_at_ms_assumed",
    ):
        events.loc[patch.index, col] = patch[col]
    events.loc[patch.index, "status"] = patch.turn
    events["repair_method"] = patch.repair_method
    for col in (
        "repair_evidence_at_ms",
        "forward_outlet_distance_m",
        "interruption_start_ms",
        "interruption_end_ms",
        "removed_point_ms",
    ):
        events[col] = patch[col]
    assert events.repair_method.notna().sum() == len(patch)

    quality = pd.read_csv(prev / "quality_15min.csv.gz", index_col=STAMP)
    old_flow = pd.read_csv(prev / "traffic_15min.csv.gz", index_col=STAMP)
    assert old_flow.index.equals(quality.index)
    assert len(quality) == pd.Period(month, freq="M").days_in_month * 96
    assert quality.counts_missing.equals(~quality.occupied_cycle_proxy_ok)
    valid = ~quality.counts_missing
    flow = pd.DataFrame(index=quality.index)
    by_arm = {}
    for arm in ARMS:
        arm_events = events[events.entry_arm.eq(arm)]
        arm_known = arm_events[arm_events.turn.isin(TURNS)]
        bins = arm_events.groupby(STAMP).size().reindex(quality.index, fill_value=0)
        assert bins.equals(quality[f"{arm}_inlet_events"])
        for turn in TURNS:
            name = f"{arm}_{turn}"
            count = (
                arm_known.loc[arm_known.turn.eq(turn)]
                .groupby(STAMP)
                .size()
                .reindex(quality.index, fill_value=0)
            )
            patched = arm_known.loc[arm_known.turn.eq(turn) & arm_known.repair_method.notna()]
            delta = patched.groupby(STAMP).size().reindex(quality.index, fill_value=0)
            assert count.equals(quality[f"{name}_observed"] + delta)
            assert (
                old_flow.loc[valid, name].astype("int64").equals(quality.loc[valid, f"{name}_observed"])
            )
            quality[f"{name}_observed"] = count
            flow[name] = count.astype("Int64").where(valid)
        counts_u = (
            arm_events.loc[arm_events.turn.eq("u_turn")]
            .groupby(STAMP)
            .size()
            .reindex(quality.index, fill_value=0)
        )
        assert counts_u.equals(quality[f"{arm}_u_turn"])
        unknown = (
            arm_events.loc[arm_events.turn.eq("unknown")]
            .groupby(STAMP)
            .size()
            .reindex(quality.index, fill_value=0)
        )
        classified = quality[[f"{arm}_{turn}_observed" for turn in TURNS]].sum(axis=1)
        assert (classified + counts_u + unknown).equals(bins)
        quality[f"{arm}_unresolved"] = unknown
        by_arm[arm] = {
            "inlet_events": len(arm_events),
            "classified_LSR": len(arm_known),
            **{t: int((arm_known.turn == t).sum()) for t in TURNS},
            "unknown": int(unknown.sum()),
            "u_turn": int(counts_u.sum()),
            "classified_fraction": len(arm_known) / len(arm_events),
            "repairs": {m: int((arm_known.repair_method == m).sum()) for m in METHODS},
        }
    quality["unresolved_inlets"] = quality[[f"{a}_unresolved" for a in ARMS]].sum(axis=1)
    quality["classified_main_turns"] = quality[[f"{label}_observed" for label in FLOW]].sum(axis=1)
    quality["all_main_inlet_events_classified"] = quality.unresolved_inlets.eq(0)
    for method in METHODS:
        quality[method] = (
            events.loc[events.repair_method.eq(method)]
            .groupby(STAMP)
            .size()
            .reindex(quality.index, fill_value=0)
        )

    events.to_csv(
        out / "vehicle_turns.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 3}
    )
    flow.to_csv(out / "traffic_15min.csv.gz")
    quality.to_csv(out / "quality_15min.csv.gz")
    pd.testing.assert_frame_equal(
        pd.read_csv(
            out / "traffic_15min.csv.gz", index_col=STAMP, dtype={name: "Int64" for name in FLOW}
        ),
        flow,
    )
    pd.testing.assert_frame_equal(pd.read_csv(out / "quality_15min.csv.gz", index_col=STAMP), quality)
    readback = pd.read_csv(
        out / "vehicle_turns.csv.gz",
        usecols=[
            "object_id",
            "entry_arm",
            "exit_arm",
            "turn",
            "status",
            "entry_bin_utc",
            "repair_method",
            "first_in_ms",
            "first_out_ms",
            "outlet_confirmed_at_ms",
            "repair_evidence_at_ms",
            "movement_available_at_ms_assumed",
        ],
        dtype={
            **{k: "Int64" for k in (*TIME_FIELDS, "repair_evidence_at_ms")},
            "repair_method": object,
        },
        low_memory=False,
    )
    pd.testing.assert_frame_equal(events[readback.columns].reset_index(drop=True), readback)
    summary = {
        "month_utc": month,
        "version": "turn-repairs-v2",
        "baseline_monthly_summary": str(prev / "monthly_summary.json"),
        "windows": len(flow),
        "coverage_proxy_ok_windows": int(valid.sum()),
        "by_arm": by_arm,
        "outputs": {f.name: file_info(f) for f in out.iterdir()},
    }
    save_json(out / "monthly_summary.json", summary)
    return summary


def apply_month(baseline, data, output, month):
    with ZipFile(data / f"{month}.zip") as bundle:
        with bundle.open("approved_turn_repairs.csv.gz") as stream:
            types = {
                name: "Int64"
                for name in (
                    *TIME_FIELDS,
                    "repair_evidence_at_ms",
                    "interruption_start_ms",
                    "interruption_end_ms",
                    "removed_point_ms",
                )
            }
            patch = pd.read_csv(stream, compression="gzip", dtype=types)
    summary = update_month(baseline, output, month, patch)
    with ZipFile(data / f"{month}.zip") as original, ZipFile(output / f"{month}.zip", "w") as rebuilt:
        for name in ("vehicle_turns.csv.gz", "traffic_15min.csv.gz", "quality_15min.csv.gz"):
            rebuilt.write(output / month / name, name)
        for name in (
            "pedestrian_crosswalks_15min.csv.gz",
            "calendar.csv.gz",
            "approved_turn_repairs.csv.gz",
        ):
            rebuilt.writestr(name, original.read(name))
    print(f"{month}: applied {len(patch):,} approved repairs", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Apply the published turn corrections to the raw monthly ledgers."
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2] / "model_data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--month", action="append", help="UTC month in YYYY-MM format. Defaults to all six months."
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    months = args.month or [f"2025-{number:02d}" for number in range(1, 7)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [
            pool.submit(apply_month, args.baseline, args.data, args.output, month) for month in months
        ]
        for future in as_completed(pending):
            future.result()


if __name__ == "__main__":
    main()
