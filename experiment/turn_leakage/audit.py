"""Independent audit of the published 12-movement feature matrices."""

import argparse
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FORMAL = "group_b.forecast.training.prepare_data"
ARMS = ("east", "west", "south", "north")
TURNS = ("left", "straight", "right")
MOVEMENTS = tuple(f"{arm}_{turn}" for arm in ARMS for turn in TURNS)
MINUTES = (60, 45, 30, 15)
FEATURES = tuple(f"past_{lag}m_{move}" for lag in MINUTES for move in MOVEMENTS)
QUARTER = 900_000
ORIGIN = "origin_timestamp_utc"
AVAILABLE = "movement_available_at_ms_assumed"
START = 1_735_689_600_000  # 2025-01-01 00:00 UTC
STOP = START + 181 * 96 * QUARTER
MONTHS = tuple(f"2025-{m:02d}" for m in range(1, 7))
SPLITS = {"train": (1, 4), "validation": (5, 5), "test": (6, 6)}
SEED = 20261209
TIME_FIELDS = (
    "first_in_ms", "first_out_ms", "outlet_confirmed_at_ms", "track_end_ms",
    AVAILABLE, "repair_evidence_at_ms",
)
EVENT_FIELDS = (
    "source_day_utc", "object_id", "entry_arm", "exit_arm", "turn", "status",
    *TIME_FIELDS, "repair_method", "tracking_points",
)
METHODS = ("inferred_east_outlet", "observed_after_short_gap", "observed_after_isolated_jump")


def utc(ms):
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).isoformat(timespec="milliseconds")


def millis(values):
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ms").asi8


def month_start(month):
    return int(datetime(2025, month, 1, tzinfo=timezone.utc).timestamp()) * 1000


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_member(archive, name, **kwargs):
    with archive.open(name) as stream:
        return pd.read_csv(stream, compression="gzip", **kwargs)


def formal_run(source_root, data, output):
    """Run the official CLI as a black box. The oracle never imports it."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".log").open("w", encoding="utf-8") as log:
        command = [sys.executable, "-B", "-m", FORMAL, "--data", str(data), "--output", str(output)]
        subprocess.run(command, cwd=source_root, stdout=log, stderr=subprocess.STDOUT, check=True)
    return output / "dataset"


def read_formal(folder):
    tables = {}
    for name in SPLITS:
        x = pd.read_csv(folder / f"X_{name}.csv.gz")
        y = pd.read_csv(folder / f"y_{name}.csv.gz")
        ix, iy = millis(x.pop(ORIGIN)), millis(y.pop(ORIGIN))
        if not np.array_equal(ix, iy) or len(set(ix)) != len(ix) or not np.all(np.diff(ix) > 0):
            raise ValueError(f"{name}: inconsistent, duplicate or unordered official X/y timestamps")
        if set(x.columns[:48]) != set(FEATURES) or len(x.columns) != 59 or set(y) != set(MOVEMENTS):
            raise ValueError(f"{name}: official feature or target schema changed")
        tables[name] = (x.set_axis(ix), y.set_axis(iy))
    return tables


def load_publication(data):
    ledgers, patches, grids, calendars = [], [], [], []
    for month in MONTHS:
        with ZipFile(data / f"{month}.zip") as pack:
            ledgers.append(read_member(
                pack, "vehicle_turns.csv.gz", usecols=EVENT_FIELDS,
                dtype={**{k: "Int64" for k in TIME_FIELDS},
                       **{k: "category" for k in ("entry_arm", "turn", "status", "repair_method")}},
            ))
            patches.append(read_member(
                pack, "approved_turn_repairs.csv.gz",
                usecols=["object_id", "source_day_utc", "entry_arm", "exit_arm", "turn",
                         "first_in_ms", AVAILABLE, "repair_method", "repair_evidence_at_ms"],
            ))
            grids.append(read_member(pack, "quality_15min.csv.gz", usecols=[
                "entry_bin_utc", "occupied_cycle_proxy_ok", *[f"{m}_observed" for m in MOVEMENTS],
            ]))
            calendars.append(read_member(pack, "calendar.csv.gz"))
    events, repairs, grid, calendar = map(lambda items: pd.concat(items, ignore_index=True),
                                          (ledgers, patches, grids, calendars))
    grid.index = millis(grid.pop("entry_bin_utc"))
    calendar.index = millis(calendar.pop(ORIGIN))
    if not np.array_equal(grid.index, np.arange(START, STOP, QUARTER)) or not grid.index.equals(calendar.index):
        raise ValueError("Published calendar and quality windows differ from the complete UTC grid")
    return events, repairs, grid, calendar


def ledger_times(events, repairs):
    labelled = events[events.turn.isin(TURNS)].copy()
    first = labelled.first_in_ms
    out, confirm = labelled.first_out_ms, labelled.outlet_confirmed_at_ms
    end, available = labelled.track_end_ms, labelled[AVAILABLE]
    evidence = labelled.repair_evidence_at_ms
    inferred = labelled.repair_method.eq(METHODS[0])
    repaired = labelled.repair_method.notna()
    # Ordinary and observed-repair tags need the second outlet point. An inferred
    # exit instead uses its archived endpoint; none of these are sensor receipts.
    rules = {
        "missing_or_reordered_time": first.isna() | end.isna() | available.isna()
        | first.gt(end) | first.ge(available),
        "ordinary_missing_or_reordered_outlet": ~inferred & (
            out.isna() | confirm.isna() | out.lt(first) | confirm.le(out) | confirm.gt(end)),
        "availability_earlier_or_later_than_archived_rule": available.ne(end + 200),
        "unknown_repair_method": repaired & ~labelled.repair_method.isin(METHODS),
        "repair_evidence_timestamp": repaired & (
            evidence.isna() | evidence.ne(end.where(inferred, confirm))),
        "inferred_outlet_should_lack_observed_confirmation": inferred & (out.notna() | confirm.notna()),
    }
    non_targets_with_availability = events.loc[~events.turn.isin(TURNS) & events[AVAILABLE].notna()]
    examples = {}
    for name, mask in rules.items():
        examples[name] = events.loc[mask[mask.fillna(True)].index, "object_id"].head(10).astype(int).tolist()
    keys = ["source_day_utc", "entry_arm", "exit_arm", "turn", "first_in_ms", AVAILABLE,
            "repair_method", "repair_evidence_at_ms"]
    published = labelled.loc[repaired].set_index("object_id")[keys].sort_index()
    approved = repairs.set_index("object_id")[keys].sort_index()
    mismatched = sorted(set(published.index) ^ set(approved.index))
    common = published.index.intersection(approved.index)
    unequal = published.loc[common].astype(str).ne(approved.loc[common].astype(str)).any(axis=1)
    examples["patch_table_disagreement"] = [int(x) for x in mismatched[:10]]
    examples["patch_table_disagreement"].extend(int(x) for x in unequal[unequal].index[:10])
    duplicate_ids = events.object_id.duplicated(keep=False)
    return labelled, {
        "ledger_rows": len(events), "classified": len(labelled), "repairs": len(approved),
        "unknown": int(events.turn.eq("unknown").sum()), "u_turn": int(events.turn.eq("u_turn").sum()),
        "excluded_turns_with_availability": {
            str(k): int(v) for k, v in non_targets_with_availability.turn.value_counts().items() if v
        },
        "repair_methods": {str(k): int(v) for k, v in repairs.repair_method.value_counts().items()},
        "duplicate_rows": int(duplicate_ids.sum()),
        "violations": {**{k: int(v.fillna(True).sum()) for k, v in rules.items()},
                       "patch_table_disagreement": len(mismatched) + int(unequal.sum())},
        "examples": examples,
    }


def published_index(labelled):
    """Index availability times by the fixed UTC entry window and movement."""
    index = {}
    buckets = labelled.first_in_ms // QUARTER * QUARTER
    groups = labelled.groupby([buckets, "entry_arm", "turn"], observed=True)[AVAILABLE]
    for (bucket, arm, turn), entries in groups:
        index[int(bucket), f"{arm}_{turn}"] = sorted(int(k) for k in entries.dropna())
    return index


def as_of(index, t):
    # This walks the four entry intervals separately and binary-searches the last
    # already-available observation in each. The formal code scatters events to origins.
    return [bisect_right(index.get((t - lag * 60_000, movement), ()), t)
            for lag in MINUTES for movement in MOVEMENTS]


def mismatches(actual, expected, names, timestamps, *, atol=0):
    bad = np.argwhere(~np.isclose(actual, expected, atol=atol, rtol=0))
    return {
        "cells": len(actual) * len(names),
        "mismatch_count": len(bad),
        "examples": [{"origin_utc": utc(timestamps[i]), "field": names[j],
                      "formal": float(actual[i, j]), "independent": float(expected[i, j])}
                     for i, j in bad[:20]],
    }


def tags_and_sample(events, tables, feature_index):
    rng = random.Random(SEED)
    tagged = {}
    for split, (x, _) in tables.items():
        for month in range(SPLITS[split][0], SPLITS[split][1] + 1):
            pool = [int(t) for t in x.index if month_start(month) <= t < month_start(month + 1)]
            tagged[f"random_{month:02d}"] = set(rng.sample(pool, min(64, len(pool))))
    origins = set().union(*(set(x.index) for x, _ in tables.values()))
    labelled = events[events.turn.isin(TURNS)].copy()
    first, available = labelled.first_in_ms, labelled[AVAILABLE]
    nearest = (first // QUARTER + 1) * QUARTER
    tagged["entry_within_1s_of_boundary"] = set(nearest[(nearest - first).le(1000)]) & origins
    tagged["late_for_first_forecast"] = set(nearest[available.gt(nearest)]) & origins
    tagged["availability_equals_origin"] = set(available[available.mod(QUARTER).eq(0)]) & origins
    tagged["post_midnight"] = {t for t in origins if t % 86_400_000 < 60 * 60_000}
    tagged["first_retained_after_month_boundary"] = {
        min(t for t in origins if t >= month_start(month)) for month in range(2, 7)
    }
    for method in METHODS:
        showing = labelled[labelled.repair_method.eq(method)]
        candidates = set()
        for lag in MINUTES:
            event_bucket = showing.first_in_ms // QUARTER * QUARTER
            origin = event_bucket + lag * 60_000
            candidates.update(origin[showing[AVAILABLE].le(origin)])
        tagged[method] = candidates & origins
    chosen = set().union(*(group if len(group) <= 64 else set(rng.sample(sorted(group), 64))
                           for group in tagged.values()))
    return {
        "seed": SEED, "unique_sampled_origins": len(chosen),
        "random_per_split": {s: sum(len(tagged[f"random_{m:02d}"]) for m in range(lo, hi + 1))
                             for s, (lo, hi) in SPLITS.items()},
        "targeted_candidates": {k: len(v) for k, v in tagged.items() if not k.startswith("random_")},
        "sample_values": len(chosen) * len(FEATURES),
        "sample_mismatch_count": int(sum(
            np.count_nonzero(x.loc[t, list(FEATURES)].to_numpy() != as_of(feature_index, t))
            for x, _ in tables.values() for t in sorted(chosen & set(x.index))
        )),
    }


def verify_tables(events, labelled, grid, calendar, tables, schema):
    feature_index = published_index(labelled)
    quality = grid.occupied_cycle_proxy_ok.to_dict()
    latest = labelled.groupby(labelled.first_in_ms // QUARTER * QUARTER)[AVAILABLE].max().to_dict()
    five_windows = {t for t in quality if all(quality.get(t - offset * QUARTER, False) for offset in range(5))}
    history_ok = {t for t in quality if all(quality.get(t - offset * QUARTER, False) for offset in range(1, 5))}
    final_labels = Counter({key: len(items) for key, items in feature_index.items()})
    summary = {
        "splits": {},
        "sample": tags_and_sample(events, tables, feature_index),
        "quality_selection": {
            "grid_windows": len(grid),
            "target_quality_pass": int(grid.occupied_cycle_proxy_ok.sum()),
            "history_only_pass": len(history_ok),
            "history_and_target_pass": len(five_windows),
            "removed_only_by_future_target_quality": len(history_ok - five_windows),
            "examples_utc": [utc(t) for t in sorted(history_ok - five_windows)[:10]],
            "by_split": {},
        },
    }
    for name, (x, y) in tables.items():
        lo, hi = (month_start(SPLITS[name][0]), month_start(SPLITS[name][1] + 1))
        month_eligible = {t for t in five_windows if lo <= t < hi}
        after_boundary = {t for t in month_eligible if max(t + QUARTER, latest.get(t, 0)) > hi}
        in_month_late_targets = {
            t for t in quality if lo <= t < hi and max(t + QUARTER, latest.get(t, 0)) > hi
        }
        expected = month_eligible - after_boundary if name != "test" else month_eligible
        actual = set(x.index)
        times = x.index.to_numpy()
        historical = np.asarray([as_of(feature_index, t) for t in times], dtype=np.int64)
        labels = np.asarray([[final_labels[t, movement] for movement in MOVEMENTS] for t in times])
        local = pd.to_datetime(times, utc=True, unit="ms").tz_convert("Europe/Vienna")
        hours = (local.hour + local.minute / 60) / 24 * (2 * np.pi)
        weekday = local.dayofweek
        day_values = {"is_weekend": weekday >= 5, "is_public_holiday": calendar.loc[times].is_public_holiday,
                      "time_of_day_sin": np.sin(hours), "time_of_day_cos": np.cos(hours),
                      **{f"local_weekday_{d}": weekday == d for d in range(7)}}
        day_columns = list(day_values)
        dropped = (history_ok - five_windows) & {t for t in quality if lo <= t < hi}
        summary["quality_selection"]["by_split"][name] = len(dropped)
        summary["splits"][name] = {
            "origins": len(times), "expected_origins": len(expected),
            "history": mismatches(x[list(FEATURES)].to_numpy(), historical, FEATURES, times),
            "calendar": mismatches(x[day_columns].to_numpy(), np.column_stack(list(day_values.values())),
                                   day_columns, times, atol=1e-12),
            "labels": mismatches(y[list(MOVEMENTS)].to_numpy(), labels, MOVEMENTS, times),
            "out_of_split_origins": [utc(t) for t in sorted(actual) if not lo <= t < hi],
            "missing_origins": [utc(t) for t in sorted(expected - actual)],
            "unexpected_origins": [utc(t) for t in sorted(actual - expected)],
            "history_starts_before_split": [utc(t) for t in sorted(actual) if t - 4 * QUARTER < lo],
            "eligible_labels_after_end": [utc(t) for t in sorted(after_boundary)],
            "all_grid_labels_after_end": [utc(t) for t in sorted(in_month_late_targets)],
            "retained_labels_after_end": [utc(t) for t in sorted(actual & after_boundary)],
            "official_boundary_purged": schema["splits"][name]["purged_label_crossing_boundary"],
            "crosses_utc_day": int(sum(t % 86_400_000 < 4 * QUARTER for t in times)),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/model_data")
    parser.add_argument("--formal-root", type=Path, default=ROOT)
    parser.add_argument("--formal-ref", default=None, help="Pinned commit if using a source snapshot")
    parser.add_argument("--work", required=True, type=Path, help="Fresh experiment directory under runs/")
    parser.add_argument("--formal-output", type=Path, help="Existing dataset directory from an unchanged formal CLI run")
    parser.add_argument("--raw-dir", action="append", type=Path, default=[])
    parser.add_argument("--reference-root", type=Path, default=ROOT)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    data, root, work = (p.resolve() for p in (args.data, args.formal_root, args.work))
    work.mkdir(parents=True, exist_ok=False)
    official = (args.formal_output.resolve() if args.formal_output
                else formal_run(root, data, work / "formal"))
    schema = json.loads((official / "schema.json").read_text(encoding="utf-8"))
    zip_hashes = {f"{month}.zip": file_sha(data / f"{month}.zip") for month in MONTHS}
    if zip_hashes != schema["source_file_hashes"]:
        raise ValueError("Formal outputs were generated from different monthly data ZIPs")
    for name in SPLITS:
        for table in ("X", "y"):
            if file_sha(official / f"{table}_{name}.csv.gz") != schema["splits"][name][f"{table}_sha256"]:
                raise ValueError(f"Formal artifact hash mismatch: {table}_{name}")
    tables = read_formal(official)
    events, repairs, grid, calendar = load_publication(data)
    labelled, evidence = ledger_times(events, repairs)
    summary = verify_tables(events, labelled, grid, calendar, tables, schema)
    official_sources = ("prepare_data.py", "data_and_metrics.py")
    formal_ref = args.formal_ref or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    summary.update({
        "formal_ref": formal_ref,
        "formal_source_sha256": {name: file_sha(root / "group_b/forecast/training" / name)
                                 for name in official_sources},
        "monthly_zip_sha256": zip_hashes,
        "evidence": evidence,
    })
    from experiment.turn_leakage.scenarios import run_scenarios
    from experiment.turn_leakage.raw_replay import run_raw_replay
    summary["synthetic"] = run_scenarios(root, work / "scenarios")
    summary["raw_replay"] = run_raw_replay(events, tables, args.raw_dir, args.reference_root.resolve(), work / "raw")
    real_tables_ok = all(
        not any(v[k]["mismatch_count"] for k in ("history", "calendar", "labels"))
        and not any(v[k] for k in ("out_of_split_origins", "missing_origins", "unexpected_origins"))
        and (s == "test" or not v["retained_labels_after_end"])
        and v["official_boundary_purged"] == (0 if s == "test" else len(v["eligible_labels_after_end"]))
        for s, v in summary["splits"].items()
    )
    summary["status"] = {
        "published_table_audit": "pass" if real_tables_ok else "fail",
        "published_ledger_time_checks": "fail" if any(evidence["violations"].values()) or evidence["duplicate_rows"] else "pass",
        "synthetic_checks": "fail" if summary["synthetic"]["failed"] else "pass",
        "raw_point_only_replay": summary["raw_replay"]["status"],
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["status"], ensure_ascii=False))
    print(f"Summary: {args.summary}")
    return 1 if "fail" in summary["status"].values() else 0


if __name__ == "__main__":
    raise SystemExit(main())

