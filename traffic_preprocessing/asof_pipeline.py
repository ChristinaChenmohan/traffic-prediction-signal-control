"""Build the vehicle-history/calendar training tables from frozen A3 replay."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from experiment.online_counting import ARMS as COUNTER_ARMS, count_asof, count_index
from .a3_events import (
    DATA, DEFAULT_CACHE, INDEX_PATH, SOLUTION_PATH, engine_receipt, frozen_solution,
    load_receipt, published_index,
)
from .pipeline import (
    ARMS, ROOT, TARGETS, file_hash, read_table, require, training_selection, write_csv, write_json,
)

TZ = "Europe/Vienna"
ORIGIN = "origin_timestamp_utc"
BASIS = "archive_replay_confirmed_at_plus_200ms"
EVENT_COLUMNS = ("object_id", "event_time_ms", "arm", "confirmed_at_ms",
                 "available_at_ms", "reference_vehicle")
COUNT_COLUMNS = [f"past_{lag}m_{arm}_confirmed" for lag in (60, 45, 30, 15) for arm in ARMS]
RAW_COLUMNS = COUNT_COLUMNS + ["local_hour", "local_minute", "local_weekday", "is_weekend", "is_public_holiday"]


def load_grid(solution):
    manifest = json.loads((DATA / "dataset_manifest.json").read_text(encoding="utf-8"))
    path = DATA / "traffic_weather_15min.csv.gz"
    for source in (path, INDEX_PATH):
        require(file_hash(source) == manifest["files"][source.name]["sha256"],
                f"Source failed manifest verification: {source.name}")
    grid, duplicates = read_table(path, ORIGIN)
    start, end = solution["splits"]["train"][0], solution["splits"]["test"][1]
    expected = pd.date_range(start, end, freq=f'{solution["bin_minutes"]}min', inclusive="left")
    require(duplicates == 0 and grid.index.equals(expected), "Invalid archived UTC grid")
    require(grid.valid_target.dtype == bool, "Missing or invalid coverage flags")
    require(grid[TARGETS].notna().all(axis=1).equals(grid.valid_target), "Target coverage mismatch")
    require(grid.loc[~grid.valid_target, TARGETS].isna().all().all(), "Partial targets in an invalid bucket")
    return grid


def load_events(cache, solution, grid):
    engine, parts, raw_ids, receipts = engine_receipt(), [], [], []
    start_ms = grid.index[0].value // 1_000_000
    end_ms = start_ms + len(grid) * solution["bin_minutes"] * 60_000
    for entry in published_index(solution):
        receipt = load_receipt(cache, entry, engine)
        require(receipt is not None, f'Missing or stale replay partition: {entry["date_utc"]}')
        receipts.append(receipt)
        with np.load(cache / f'{entry["date_utc"]}.npz', allow_pickle=False) as partition:
            ids = partition["raw_ids"]
            events = {name: partition[name] for name in EVENT_COLUMNS}
            require(len(ids) == receipt["raw_track_ids"] and np.all(ids[1:] > ids[:-1]),
                    f'Malformed ID list in {entry["date_utc"]}')
            require(len(events["object_id"]) == receipt["inlet_events"]
                    and np.all(events["object_id"][1:] > events["object_id"][:-1])
                    and np.isin(events["object_id"], ids, assume_unique=True).all(),
                    f'Malformed inlet ID list in {entry["date_utc"]}')
            require(np.all((events["arm"] >= 0) & (events["arm"] < len(COUNTER_ARMS))), "Invalid inlet code")
            raw_ids.append(ids)
            keep = (events["event_time_ms"] >= start_ms) & (events["event_time_ms"] < end_ms)
            parts.append(pd.DataFrame({name: values[keep] for name, values in events.items()})
                         .assign(source_partition_utc=entry["date_utc"]))
    ids = np.concatenate(raw_ids)
    require(len(np.unique(ids)) == len(ids), "Duplicate object IDs across raw partitions")
    events = pd.concat(parts, ignore_index=True)
    # Event codes come from the official counter, which uses north/east/south/west.
    events["arm"] = pd.Categorical.from_codes(events["arm"].to_numpy(np.int8), COUNTER_ARMS)
    confirmed = events.confirmed_at_ms.ge(0)
    require(events.loc[~confirmed, ["confirmed_at_ms", "available_at_ms"]].eq(-1).all().all(),
            "Unexpected sentinel for an unconfirmed event")
    require(events.loc[confirmed, "confirmed_at_ms"].ge(events.loc[confirmed, "event_time_ms"]).all(),
            "Vehicle confirmed before its entry time")
    require(events.loc[confirmed, "available_at_ms"].sub(events.loc[confirmed, "confirmed_at_ms"])
            .eq(solution["archive_replay_assumed_processing_latency_ms"]).all(), "Replay delay differs from frozen protocol")
    return events, receipts


def bucket_counts(events, mask, grid, bin_minutes):
    start_ms = grid.index[0].value // 1_000_000
    bucket = (events.loc[mask, "event_time_ms"].to_numpy() - start_ms) // (bin_minutes * 60_000)
    arm = pd.Categorical(events.loc[mask, "arm"], categories=ARMS).codes
    counts = np.bincount(bucket * len(ARMS) + arm, minlength=len(grid) * len(ARMS))
    return pd.DataFrame(counts.reshape(len(grid), len(ARMS)), index=grid.index, columns=ARMS)


def query_history(grid, events, offsets):
    """Archived comparison profile: coverage comes from retrospective flags.

    Runtime-style availability checks must use query_history_asof instead.
    Keeping this entry point preserves the published 10,722-row dataset.
    """
    lookup = count_index(events)
    origins = grid.index.as_unit("ms").asi8
    inputs, audit = pd.DataFrame(index=grid.index), pd.DataFrame(index=grid.index)
    max_used = np.full(len(origins), -1, dtype=np.int64)
    for lag in offsets:
        keys = grid.index - pd.Timedelta(minutes=lag)
        present = keys.isin(grid.index)
        covered = grid.valid_target.reindex(keys, fill_value=False).to_numpy(bool)
        audit[f"past_{lag}m_present"] = present
        audit[f"past_{lag}m_covered"] = covered
        positions = np.flatnonzero(covered)
        for arm in ARMS:
            counts = np.zeros(len(origins), dtype=np.int64)
            for i in positions:
                origin = int(origins[i])
                bucket = origin - lag * 60_000
                count = count_asof(lookup, bucket, arm, origin)
                counts[i] = count
                if count:
                    max_used[i] = max(max_used[i], lookup[bucket, arm][count - 1])
            inputs[f"past_{lag}m_{arm}_confirmed"] = pd.array(counts, dtype="Int64")
            inputs.loc[~covered, f"past_{lag}m_{arm}_confirmed"] = pd.NA
    require(np.all(max_used <= origins), "A snapshot consumed a future-available event")
    return inputs, audit, pd.Series(max_used, index=grid.index, name="max_available_at_ms_used")


def query_history_asof(events, cycles, origins):
    """Count and assess occupied-cycle coverage using only observations received by t.

    No target or retrospective coverage flags are accepted. Cycles remain an
    archive-selected observation proxy, not measured detector health logs.
    """
    from .asof.history import build_history
    return build_history(events, cycles, origins)


def split_metadata(index, solution):
    result = pd.DataFrame({"split": "outside_splits", "history_inside_split": False}, index=index)
    earliest = index - pd.Timedelta(minutes=max(solution["history_offsets_minutes"]))
    target_end = index + pd.Timedelta(minutes=solution["forecast_minutes"])
    for split, (start, end) in solution["splits"].items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        inside = (index >= start) & (target_end <= end)
        require(not result.loc[inside, "split"].ne("outside_splits").any(), "Temporal splits overlap")
        result.loc[inside, "split"] = split
        result.loc[inside, "history_inside_split"] = earliest[inside] >= start
    return result


def build_tables(grid, events, solution):
    offsets = solution["history_offsets_minutes"]
    inputs, history, last_used = query_history(grid, events, offsets)
    local = grid.index.tz_convert(TZ)
    for field, expected in (("local_hour", local.hour), ("local_weekday", local.dayofweek),
                            ("is_weekend", local.dayofweek >= 5)):
        require(np.array_equal(grid[field], expected), f"Incorrect local calendar field: {field}")
    require(grid.is_public_holiday.dtype == bool, "Invalid public holiday flags")
    inputs = inputs.assign(local_hour=local.hour, local_minute=local.minute, local_weekday=local.dayofweek,
                           is_weekend=local.dayofweek >= 5, is_public_holiday=grid.is_public_holiday)
    audit = split_metadata(grid.index, solution).join(history)
    audit["target_covered"] = grid.valid_target
    audit["history_present"] = history.filter(like="_present").all(axis=1)
    audit["history_covered"] = history.filter(like="_covered").all(axis=1)
    audit["max_available_at_ms_used"] = last_used.where(last_used >= 0).astype("Int64")
    checks = ["target_covered", "history_present", "history_covered", "history_inside_split"]
    retained = pd.Series(True, index=grid.index)
    funnel = []
    for name in checks:
        previous = int(retained.sum())
        retained &= audit[name]
        funnel.append({"check": name, "remaining": int(retained.sum()),
                       "removed_at_step": previous - int(retained.sum())})
    audit["retained"] = retained
    audit["exclusion_reasons"] = [";".join(name for name in checks if not row[name])
                                  for row in audit[checks].to_dict("records")]
    return inputs, audit, funnel


def validate_published_snapshots(inputs, grid):
    reports = ROOT / "experiment/reports"
    sources = [reports / "v1/asof_history_snapshots.csv.gz",
               *sorted((reports / "v2").glob("snapshots_*_A3.csv.gz"))]
    checked = {}
    for path in sources:
        source, duplicates = read_table(path, ORIGIN)
        require(duplicates == 0, f"Duplicated published snapshots: {path.name}")
        for line in inputs.filter(like="past_").columns:
            base = line.removesuffix("_confirmed")
            name = base if base in source else base + "_confirmed_by_origin"
            np.testing.assert_array_equal(inputs.loc[source.index, line].to_numpy(np.int64),
                                          source[name].to_numpy(np.int64))
        checked[path.relative_to(reports).as_posix()] = len(source) * len(inputs.filter(like="past_").columns)
    march = json.loads((reports / "march_validation/results.json").read_text(encoding="utf-8"))
    common = grid.valid_target.copy()
    for lag in range(1, 6):
        common &= grid.valid_target.shift(lag, fill_value=False)
    in_march = (grid.index >= pd.Timestamp(march["utc_start"], tz="UTC")) & (
        grid.index < pd.Timestamp(march["utc_end_exclusive"], tz="UTC"))
    origins = grid.index[common & in_march]
    require(len(origins) == march["common_origins"], "March evaluation sample changed")
    recent = inputs.loc[origins, [f"past_15m_{arm}_confirmed" for arm in ARMS]].to_numpy(np.int64)
    error = recent - grid.loc[origins, TARGETS].to_numpy(np.int64)
    np.testing.assert_allclose([np.abs(error).mean(), np.sqrt(np.square(error).mean())],
                               [march["metrics"]["scheme_a"]["mae"], march["metrics"]["scheme_a"]["rmse"]],
                               rtol=0, atol=1e-12)
    return checked, len(origins)


def validate_main_inputs(inputs):
    require(list(inputs.columns) == RAW_COLUMNS, "Expected the exact 21 upstream raw columns in order; extra/legacy fields rejected")
    require(isinstance(inputs.index, pd.DatetimeIndex) and inputs.index.tz is not None
            and inputs.index.is_unique and inputs.index.is_monotonic_increasing,
            "Inputs need ordered unique timezone-aware forecast origins")
    require((inputs.index.as_unit("ns").asi8 % 900000000000 == 0).all(), "Origins must follow the UTC 15-minute grid")
    require(np.isfinite(inputs.to_numpy(dtype=float)).all(), "Required history/calendar cannot be missing or non-finite")
    counts = inputs[COUNT_COLUMNS].to_numpy(float)
    require(((counts >= 0) & (counts == np.floor(counts))).all(), "History counts must be nonnegative integers")
    local = inputs.index.tz_convert(TZ)
    for field, expected in (("local_hour", local.hour), ("local_minute", local.minute),
                            ("local_weekday", local.dayofweek), ("is_weekend", local.dayofweek >= 5)):
        require(np.array_equal(inputs[field], expected), f"Calendar disagrees with forecast origin: {field}")
    require(inputs.is_public_holiday.isin([0, 1, False, True]).all(), "Public holiday flag must be binary")


def encode_inputs(inputs):
    validate_main_inputs(inputs)
    degrees = 2 * np.pi * (inputs.local_hour.to_numpy() * 60 + inputs.local_minute.to_numpy()) / 1440
    features = inputs.drop(columns=["local_hour", "local_minute", "local_weekday"]).astype(float)
    features["time_of_day_sin"], features["time_of_day_cos"] = np.sin(degrees), np.cos(degrees)
    for day in range(7):
        features[f"local_weekday_{day}"] = inputs.local_weekday.eq(day).astype(float)
    require(np.isfinite(features.to_numpy()).all(), "Missing or invalid values in selected training inputs")
    return features


def fit_main_processor(train_inputs):
    validate_main_inputs(train_inputs)
    start, end = map(pd.Timestamp, frozen_solution()["splits"]["train"])
    require(len(train_inputs) > 0 and (train_inputs.index - pd.Timedelta(hours=1) >= start).all()
            and (train_inputs.index + pd.Timedelta(minutes=15) <= end).all(), "Processor fit must use the frozen training split only")
    encoded = encode_inputs(train_inputs)
    kept, dropped = training_selection(encoded)
    numeric = [column for column in kept
               if column.startswith(("past_", "time_of_day_"))]
    scaler = StandardScaler().fit(encoded[numeric])
    return {"raw_columns": train_inputs.columns.tolist(), "encoded_columns": encoded.columns.tolist(),
            "selected_columns": kept, "dropped_columns": dropped, "continuous_columns": numeric,
            "fit_split": "train", "fit_rows": len(train_inputs),
            "fit_origin_start": train_inputs.index.min().isoformat(),
            "fit_origin_end": train_inputs.index.max().isoformat(), "scaler": scaler}


def transform_main(inputs, bundle, standardized=True):
    validate_main_inputs(inputs)
    require(bundle.get("raw_columns") == RAW_COLUMNS, "Incompatible or legacy processor schema")
    selected, numeric = bundle["selected_columns"], bundle["continuous_columns"]
    require(len(selected) == len(set(selected)) and set(selected).issubset(bundle["encoded_columns"]), "Invalid selected feature schema")
    require(numeric == [c for c in selected if c.startswith(("past_", "time_of_day_"))], "Invalid scaler column schema")
    require(list(bundle["scaler"].feature_names_in_) == numeric, "Scaler/schema order mismatch")
    encoded = encode_inputs(inputs[bundle["raw_columns"]])
    result = encoded[bundle["selected_columns"]].copy()
    if standardized:
        columns = bundle["continuous_columns"]
        result.loc[:, columns] = bundle["scaler"].transform(result[columns])
    return result


def field_dictionary(inputs, bundle):
    entries = {ORIGIN: "UTC timestamp at which the forecast is issued."}
    for name in inputs.columns:
        entries[name] = {
            "local_hour": "Hour in Europe/Vienna.", "local_minute": "Minute in Europe/Vienna.",
            "local_weekday": "Local weekday from 0 (Monday) to 6 (Sunday).",
            "is_weekend": "Local date falls on Saturday or Sunday.",
            "is_public_holiday": "Published Austria public holiday flag for the local date.",
        }.get(name, "A3 entries in the named 15-minute inlet bin, available by the forecast origin.")
    for target in TARGETS:
        entries[target] = "Final offline vehicle first-touch count in the next 15 minutes."
    for name in bundle["selected_columns"]:
        if name not in entries:
            entries[name] = ("Deterministic local clock-cycle feature."
                             if name.startswith("time_of_day") else "Indicator for the numbered local weekday.")
    return entries


def event_audit(events, grid, difference):
    confirmed = events.confirmed_at_ms.ge(0)
    reference = events.reference_vehicle
    chosen = events.loc[confirmed]
    delay = (chosen.confirmed_at_ms - chosen.event_time_ms) / 1000
    available_delay = (chosen.available_at_ms - chosen.event_time_ms) / 1000
    scope = pd.DataFrame({
        "month": pd.to_datetime(events.event_time_ms, unit="ms", utc=True).dt.strftime("%Y-%m"),
        "arm": events.arm, "reference_vehicle": reference, "confirmed": confirmed,
        "shared": confirmed & reference, "confirmed_only": confirmed & ~reference,
        "reference_only": reference & ~confirmed,
    })
    groups = scope.groupby(["month", "arm"], observed=True, sort=True)
    monthly = groups[["reference_vehicle", "confirmed", "shared", "confirmed_only", "reference_only"]].sum()
    monthly["reference_confirmation_fraction"] = monthly.shared / monthly.reference_vehicle
    return monthly, {
        "inlet_events": len(events), "confirmed_events": int(confirmed.sum()),
        "reference_events": int(reference.sum()), "confirmed_reference_events": int((confirmed & reference).sum()),
        "confirmed_only": int((confirmed & ~reference).sum()), "reference_only": int((reference & ~confirmed).sum()),
        "reference_confirmation_fraction": float((confirmed & reference).sum() / reference.sum()),
        "confirmation_delay_p95_seconds": float(delay.quantile(.95)),
        "simulated_availability_delay_p95_seconds": float(available_delay.quantile(.95)),
        "simulated_availability_delay_p99_seconds": float(available_delay.quantile(.99)),
        "available_after_entry_bucket": int(chosen.available_at_ms.gt(
            (chosen.event_time_ms // 900_000 + 1) * 900_000).sum()),
        "valid_bin_final_count_mae": float(difference.loc[grid.valid_target].abs().to_numpy().mean()),
        "valid_bin_signed_difference_by_arm": difference.loc[grid.valid_target].mean().to_dict(),
    }


def build(cache, stage, solution):
    require(solution["bin_minutes"] == solution["forecast_minutes"] == 15
            and solution["history_offsets_minutes"] == [60, 45, 30, 15], "Expected the frozen 15-minute grid")
    grid = load_grid(solution)
    require(solution["target_order"] == TARGETS, "Frozen target order disagrees with the loader")
    print("Loading and checking 181 replay partitions.", flush=True)
    events, receipts = load_events(cache, solution, grid)
    counts = bucket_counts(events, events.reference_vehicle, grid, solution["bin_minutes"])
    archive_counts = grid[[f"{arm}_first_touch" for arm in ARMS]]
    np.testing.assert_array_equal(counts, archive_counts)
    np.testing.assert_array_equal(counts.loc[grid.valid_target], grid.loc[grid.valid_target, TARGETS])
    inputs, audit, funnel = build_tables(grid, events, solution)
    matched, march = validate_published_snapshots(inputs, grid)
    labels = grid[TARGETS].astype("Int64")
    mask = audit.retained
    require(inputs.loc[mask].notna().all().all() and labels.loc[mask].notna().all().all(),
            "A selected input or target is missing")
    reference_difference = bucket_counts(events, events.confirmed_at_ms.ge(0),
                                         grid, solution["bin_minutes"]) - counts
    monthly, statistics = event_audit(events, grid, reference_difference)
    events["rule_version"] = solution["solution_version"]
    events["availability_basis"] = BASIS
    print("Writing verified vehicle events and training artifacts.", flush=True)
    events.to_csv(stage / "vehicle_entry_events.csv.gz", index=False, lineterminator="\n",
                  compression={"method": "gzip", "compresslevel": 3, "mtime": 0}, chunksize=100_000)
    write_csv(stage / "monthly_event_audit.csv.gz", monthly)
    write_csv(stage / "sample_audit.csv.gz", audit)
    write_csv(stage / "inputs_asof_all_origins.csv.gz", inputs)
    write_csv(stage / "targets_reference_all_origins.csv.gz", labels)
    pieces = {split: inputs.loc[mask & audit.split.eq(split)] for split in solution["splits"]}
    require(all(len(part) > 0 for part in pieces.values()), "A time split has no eligible samples")
    selected = audit.loc[mask, ["split"]].copy()
    selected["history_start_utc"] = selected.index - pd.Timedelta(minutes=max(solution["history_offsets_minutes"]))
    selected["target_end_exclusive_utc"] = selected.index + pd.Timedelta(minutes=solution["forecast_minutes"])
    write_csv(stage / "split_index.csv.gz", selected)
    bundle = fit_main_processor(pieces["train"])
    bundle_path = stage / "preprocessor.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    saved = joblib.load(bundle_path)
    for split, part in pieces.items():
        label = labels.loc[part.index].astype("int64")
        require(part.index.equals(label.index), "X/y timestamps do not match")
        write_csv(stage / f"inputs_{split}.csv.gz", part)
        write_csv(stage / f"y_{split}.csv.gz", label)
        for variant in ("unscaled", "standardized"):
            transformed = transform_main(part, saved, variant == "standardized")
            if split == "train" and variant == "standardized":
                numerical = transformed[saved["continuous_columns"]]
                np.testing.assert_allclose(numerical.mean(), 0, atol=1e-11)
                np.testing.assert_allclose(numerical.std(ddof=0), 1, atol=1e-11)
            write_csv(stage / f"X_{split}_{variant}.csv.gz", transformed)
    write_json(stage / "feature_schema.json", {k: v for k, v in bundle.items() if k != "scaler"})
    write_json(stage / "field_dictionary.json", field_dictionary(inputs, bundle))
    write_json(stage / "frozen_solution.json", solution)
    report = {
        "rule": "A3", "availability_basis": BASIS, "simulated_delay_ms": 200,
        "published_reference_mismatch_cells": 0, "late_input_windows": 0,
        "published_snapshots_checked": matched, "march_reproduced_origins": march,
        "source_partitions": len(receipts), "raw_rows": sum(row["raw_rows"] for row in receipts),
        "raw_track_ids": sum(row["raw_track_ids"] for row in receipts),
        "prefix_checks": sum(row["real_prefix_checks"] for row in receipts),
        "expected_origins": len(grid), "retained_rows": int(mask.sum()),
        "split_rows": {name: len(part) for name, part in pieces.items()},
        "business_input_columns": len(inputs.columns), "model_feature_columns": len(bundle["selected_columns"]),
        "sample_funnel": funnel, "event_statistics": statistics,
    }
    write_json(stage / "quality_report.json", report)
    write_json(stage / "source_receipts.json", receipts)
    write_json(stage / "manifest.json", {
        "schema_version": 1, "solution_sha256": file_hash(SOLUTION_PATH),
        "implementation_sha256": file_hash(__file__),
        "source_manifest_sha256": file_hash(DATA / "dataset_manifest.json"),
        "files": {path.name: {"bytes": path.stat().st_size, "sha256": file_hash(path)}
                  for path in sorted(stage.iterdir())},
    })
    return report


def main():
    solution = frozen_solution()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=ROOT / solution["next_dataset_directory"])
    args = parser.parse_args()
    output = args.output.resolve()
    require(not output.exists(), f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".a3-build-", dir=output.parent) as temporary:
        stage = Path(temporary) / "verified"
        stage.mkdir()
        report = build(args.cache.resolve(), stage, solution)
        os.replace(stage, output)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
