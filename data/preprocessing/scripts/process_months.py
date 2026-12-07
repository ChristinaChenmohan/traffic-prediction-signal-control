"""Resumable, audited monthly SIT-PET vehicle processing. Originals are read-only."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
import argparse
import json
import traceback
import time
import numpy as np
import pandas as pd
import traffic_day as d

VERSION = "monthly-v1"
REFERENCE = Path(__file__).resolve().parents[1] / "raw_reference"
INTS = [
    "first_in_ms",
    "first_out_ms",
    "outlet_confirmed_at_ms",
    "track_start_ms",
    "track_end_ms",
    "movement_available_at_ms_assumed",
]


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    d.save_json(temp, value)
    temp.replace(path)


def stage_day(day, raw, reference, stage):
    out = stage / day
    report = out / "audit_summary.json"
    if report.exists():
        result = json.loads(report.read_text(encoding="utf-8"))
        if result["code_sha256"] != d.sha256(Path(d.__file__)):
            raise ValueError("Cached daily code differs: " + day)
        for name in ["all_id_bounds.csv.gz", "observation_cycles.npz", "vehicle_turns.csv.gz"]:
            if not (out / name).is_file():
                raise ValueError("Incomplete daily checkpoint: " + day)
        return result
    if out.exists() and any(out.iterdir()):
        # Preserve interrupted work for inspection, then use a fresh directory.
        out.rename(out.with_name(day + ".interrupted-" + str(time.time_ns())))
    stage.mkdir(parents=True, exist_ok=True)
    with (stage / (day + ".log")).open("w", encoding="utf-8") as log:
        with redirect_stdout(log), redirect_stderr(log):
            return d.run(raw, reference, out, day, match_baseline=False, save_cycles=True)


def load_ledger(day, stage):
    frame = pd.read_csv(stage / day / "vehicle_turns.csv.gz", dtype={c: "Int64" for c in INTS})
    frame = frame.rename(columns={"date_utc": "source_day_utc"})
    frame["object_type"] = "vehicle"
    frame["turn"] = frame["turn"].fillna(frame.status.where(frame.status.eq("u_turn"), "unknown"))
    return frame


def cycles_for(day, stage):
    with np.load(stage / day / "observation_cycles.npz") as data:
        return np.r_[data["first_ms"], data["first_ms"][0] + np.cumsum(data["deltas"], dtype=np.int64)]


def check_ids(days, root, stage):
    """Compare all source pairs with overlapping ID ranges, including non-vehicles."""
    bounds = {}
    for day in days:
        x = pd.read_csv(stage / day / "all_id_bounds.csv.gz")
        if x.object_id.duplicated().any():
            raise ValueError("Repeated ID within source: " + day)
        bounds[day] = x.object_id.to_numpy(np.int64)
    overlaps = []
    for i, day in enumerate(days):
        a = bounds[day]
        for other in days[:i]:
            b = bounds[other]
            if a.min() > b.max() or b.min() > a.max():
                continue
            common = np.intersect1d(a, b, assume_unique=True)
            if len(common):
                overlaps.append(
                    {
                        "source_a": other,
                        "source_b": day,
                        "count": len(common),
                        "sample_ids": common[:25].tolist(),
                    }
                )
    result = {
        "status": "passed" if not overlaps else "requires_raw_track_stitching",
        "source_files": len(days),
        "raw_ids": sum(map(len, bounds.values())),
        "cross_source_duplicate_groups": overlaps,
    }
    atomic_json(root / "cross_file_id_audit.json", result)
    if overlaps:
        raise ValueError("Cross-file IDs require stitching; see cross_file_id_audit.json")
    return result


def monthly_frames(month, ledgers, cycles):
    start = pd.Timestamp(month + "-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    lo, hi = start.value // 1_000_000, end.value // 1_000_000
    all_rows = pd.concat(ledgers, ignore_index=True)
    entries = all_rows.loc[all_rows.first_in_ms.ge(lo) & all_rows.first_in_ms.lt(hi)].copy()
    if entries.object_id.duplicated().any():
        raise ValueError("Duplicate monthly inlet event")
    entries["entry_in_selected_day"] = True
    daily_quality = []
    for day in pd.date_range(start, end, inclusive="left", freq="D"):
        first = day.value // 1_000_000
        lower, upper = np.searchsorted(cycles, [first, first + 86_400_000])
        daily_quality.append(d.coverage_table(cycles[lower:upper], day.strftime("%Y-%m-%d")))
    quality = pd.concat(daily_quality, ignore_index=True)
    counts, quality = d.aggregate(entries, quality)
    # Always retain unmasked observed L/S/R counts in quality for reconciliation.
    for arm in d.ARMS:
        for turn in d.TURNS:
            series = (
                entries.loc[entries.entry_arm.eq(arm) & entries.turn.eq(turn)]
                .groupby("entry_bin_utc")
                .size()
            )
            quality[f"{arm}_{turn}_observed"] = series.reindex(quality.index, fill_value=0)
    quality["counts_missing"] = ~quality.occupied_cycle_proxy_ok
    entries["entry_date_utc"] = pd.to_datetime(entries.first_in_ms, unit="ms", utc=True).dt.strftime(
        "%Y-%m-%d"
    )
    entries = entries.drop(columns="entry_in_selected_day").sort_values(["first_in_ms", "object_id"])
    unassigned = all_rows.loc[
        all_rows.entry_arm.isna() & all_rows.source_day_utc.str.startswith(month)
    ].copy()
    unassigned = unassigned.drop(columns=["entry_in_selected_day"])
    return entries, unassigned, counts, quality


def finalize_month(month, days, reports, id_audit, root, stage, reference):
    start = pd.Timestamp(month + "-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    near = [x for x in days if start - pd.Timedelta(days=1) <= pd.Timestamp(x, tz="UTC") <= end]
    ledgers = [load_ledger(x, stage) for x in near]
    lo, hi = start.value // 1_000_000, end.value // 1_000_000
    arrays = []
    for day in near:
        c = cycles_for(day, stage)
        arrays.append(c[(c >= lo) & (c < hi)])
    cycles = np.unique(np.concatenate(arrays))
    entries, unassigned, counts, quality = monthly_frames(month, ledgers, cycles)
    old_path = reference / "reference_inlets.csv.gz"
    old = pd.read_csv(old_path, usecols=["origin_timestamp_utc"] + [a + "_first_touch" for a in d.ARMS])
    old.index = pd.to_datetime(old.pop("origin_timestamp_utc"), utc=True)
    old = old.loc[(old.index >= start) & (old.index < end)]
    old.columns = list(d.ARMS)
    new = entries.groupby(["entry_bin_utc", "entry_arm"]).size().unstack(fill_value=0)
    new.index = pd.to_datetime(new.index, utc=True)
    if len(old) != len(counts) or old.index.duplicated().any():
        raise ValueError("Reference grid incomplete for " + month)
    new = new.reindex(index=old.index, columns=d.ARMS, fill_value=0)
    diff = new - old
    recon = {
        "status": "matched" if not diff.to_numpy().any() else "mismatch",
        "matching_cells": int((diff == 0).to_numpy().sum()),
        "total_cells": diff.size,
        "max_absolute_cell_difference": int(diff.abs().to_numpy().max()),
        "old_total": int(old.to_numpy().sum()),
        "new_total": int(new.to_numpy().sum()),
        "reference_sha256": d.sha256(old_path),
    }
    if recon["status"] != "matched":
        diff.loc[diff.ne(0).any(axis=1)].to_csv(root / (month + "_baseline_differences.csv"))
        atomic_json(root / (month + "_baseline_failure.json"), recon)
        raise ValueError("Monthly global entry-time counts differ from baseline: " + month)
    out = root / month
    out.mkdir(exist_ok=True)
    frames = {
        "vehicle_turns.csv.gz": entries,
        "unassigned_vehicles.csv.gz": unassigned,
        "traffic_15min.csv.gz": counts.reset_index(),
        "quality_15min.csv.gz": quality.reset_index(),
    }
    outputs = {}
    for name, frame in frames.items():
        temp = out / (name + ".tmp")
        frame.to_csv(temp, index=False, compression={"method": "gzip", "mtime": 0})
        temp.replace(out / name)
        outputs[name] = {
            "rows": len(frame),
            "bytes": (out / name).stat().st_size,
            "sha256": d.sha256(out / name),
        }
    slips = pd.concat(
        [pd.read_csv(stage / day / "bypass_passages.csv") for day in near], ignore_index=True
    )
    if not slips.empty:
        slips = slips.loc[slips.first_gate_ms.ge(lo) & slips.first_gate_ms.lt(hi)]
    slips.to_csv(
        out / "bypass_passages.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    by_arm = {}
    for arm in d.ARMS:
        x = entries.loc[entries.entry_arm.eq(arm)]
        by_arm[arm] = {
            "inlet_events": len(x),
            **{t: int(x.turn.eq(t).sum()) for t in (*d.TURNS, "u_turn", "unknown")},
            "classified_fraction": float(x.turn.isin(d.TURNS).mean()) if len(x) else None,
        }
    report = {
        "status": "completed_vehicle_processing",
        "version": VERSION,
        "month_utc": month,
        "inlet_events": len(entries),
        "classified_LSR": int(entries.turn.isin(d.TURNS).sum()),
        "unassigned_vehicle_tracks": len(unassigned),
        "windows": len(counts),
        "coverage_proxy_ok_windows": int(quality.occupied_cycle_proxy_ok.sum()),
        "cross_source_month_entries": int(entries.source_day_utc.str[:7].ne(month).sum()),
        "by_arm": by_arm,
        "baseline_reconciliation": recon,
        "cross_file_id_check": "passed",
        "checked_source_files": id_audit["source_files"],
        "sources": [reports[x]["source"] for x in near],
        "protocol": reports[near[0]]["protocol"],
        "outputs": outputs,
        "limitations": [
            "Classification coverage is not classification accuracy.",
            "Counts are observed classified vehicles, not full traffic ground truth.",
            "Occupied-cycle coverage is a proxy, not detector uptime.",
            "No source before Jan 1 or after Jun 30 is available; dataset edges are censored.",
            "No signal alignment, X/y generation, or model training performed.",
        ],
    }
    report["protocol"][
        "day_boundary_policy"
    ] = "all source entries retained; bucket by actual UTC first inlet; neighbor source cycles merged; all-ID duplicate audit"
    atomic_json(out / "monthly_summary.json", report)
    print(
        f'MONTH COMPLETE {month}: {len(entries):,} entries, {len(counts)} windows; baseline {recon["matching_cells"]}/{recon["total_cells"]}',
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    root = args.output.resolve()
    stage = root / "daily"
    reference = args.reference.resolve()
    root.mkdir(parents=True, exist_ok=True)
    index_path = reference / "raw_tracks_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8-sig"))
    days = sorted(x["date_utc"] for x in index if "2025-01-01" <= x["date_utc"] <= "2025-06-30")
    if len(days) != 181:
        raise ValueError("Expected 181 source days")
    for x in index:
        if x["date_utc"] in days and (args.raw / x["name"]).stat().st_size != x["size_bytes"]:
            raise ValueError("Source size differs: " + x["name"])
    state = {
        "status": "running",
        "version": VERSION,
        "completed_days": [],
        "completed_months": [],
        "source_days": len(days),
        "daily_code_sha256": d.sha256(Path(d.__file__)),
        "orchestrator_sha256": d.sha256(Path(__file__)),
        "raw_index_sha256": d.sha256(index_path),
    }
    reports, months = {}, {}
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for month in [f"2025-{m:02}" for m in range(1, 7)]:
                end = pd.Timestamp(month + "-01") + pd.offsets.MonthBegin(1)
                needed = [x for x in days if x <= end.strftime("%Y-%m-%d") and x not in reports]
                jobs = {pool.submit(stage_day, x, args.raw, reference, stage): x for x in needed}
                for future in as_completed(jobs):
                    day = jobs[future]
                    reports[day] = future.result()
                    # All source timestamps must lie within the neighboring-day scope used above.
                    origin = pd.Timestamp(day, tz="UTC").value // 1_000_000
                    r = reports[day]
                    if (
                        r["cycles_first_ms"] < origin - 86400000
                        or r["cycles_last_ms"] >= origin + 2 * 86400000
                    ):
                        raise ValueError("Unexpected source timestamp span: " + day)
                    state["completed_days"] = sorted(reports)
                    atomic_json(root / "processing_manifest.json", state)
                    print(f'DAY COMPLETE {day} ({len(reports)}/181), {r["seconds"]:.1f}s', flush=True)
                audit = check_ids(sorted(reports), root, stage)
                months[month] = finalize_month(
                    month, sorted(reports), reports, audit, root, stage, reference
                )
                state["completed_months"] = sorted(months)
                atomic_json(root / "processing_manifest.json", state)
        all_ledgers = pd.concat([load_ledger(x, stage) for x in days], ignore_index=True)
        outside = all_ledgers.loc[
            all_ledgers.first_in_ms.notna()
            & (
                all_ledgers.first_in_ms.lt(pd.Timestamp("2025-01-01", tz="UTC").value // 1000000)
                | all_ledgers.first_in_ms.ge(pd.Timestamp("2025-07-01", tz="UTC").value // 1000000)
            )
        ]
        outside.to_csv(root / "boundary_events_outside_period.csv.gz", index=False, compression="gzip")
        state.update(
            status="completed_vehicle_processing",
            raw_rows=sum(x["diagnostics"]["raw_rows"] for x in reports.values()),
            inlet_events=sum(x["inlet_events"] for x in months.values()),
            classified_LSR=sum(x["classified_LSR"] for x in months.values()),
            boundary_events_outside_period=len(outside),
            source_hashes=[reports[x]["source"] for x in days],
        )
        atomic_json(root / "processing_manifest.json", state)
        print("ALL SIX MONTHS COMPLETE", flush=True)
    except Exception as exc:
        state.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        atomic_json(root / "processing_manifest.json", state)
        raise


if __name__ == "__main__":
    main()
