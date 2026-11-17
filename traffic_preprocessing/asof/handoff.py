"""Verify the shared training package and reconstruct its train-only processor.

No raw download, event extraction or replacement of the published dataset.
"""

from functools import lru_cache
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..asof_pipeline import (RAW_COLUMNS, fit_main_processor, frozen_solution,
                             load_grid, query_history_asof, split_metadata, transform_main)
from .common import COUNTS, ROOT, TARGETS, digest, implementation_digest, read_json, require, write_csv, write_json

DATA = ROOT / "data/training/sitpet_asof_v1"
OUTPUT = ROOT / "data/preprocessed/sitpet_asof_handoff_v1"
CACHE = ROOT / "data/preprocessed/.sitpet_asof_cache_v1/partitions"


def read_frame(path):
    frame = pd.read_csv(path, index_col=0)
    frame.index = pd.to_datetime(frame.index, utc=True)
    require(frame.index.is_unique and frame.index.is_monotonic_increasing, f"Invalid index: {path.name}")
    return frame


def recover_raw_inputs(unscaled, grid):
    """Recover the upstream 21-column business inputs, never infer labels."""
    inputs = unscaled[COUNTS].copy()
    local = inputs.index.tz_convert("Europe/Vienna")
    inputs["local_hour"], inputs["local_minute"] = local.hour, local.minute
    inputs["local_weekday"] = local.dayofweek
    inputs["is_weekend"] = local.dayofweek >= 5
    inputs["is_public_holiday"] = grid.loc[inputs.index, "is_public_holiday"].to_numpy()
    require(list(inputs.columns) == RAW_COLUMNS, "Recovered business schema changed")
    return inputs


def audit_cached_history(published):
    """Independent event/coverage queries on previously verified local partitions.

    Published rows are not removed or relabelled. Missing source/cache coverage
    is reported as unassessed, not a passing full-half-year replay.
    """
    if not CACHE.exists():
        return {"performed": False, "reason": "No local raw replay caches; public package verification does not require them"}
    index = {e["date_utc"]: e for e in read_json(ROOT / "data/processed/sitpet_v1_1/raw_tracks_index.json")}
    records, bounds = {}, {}
    for path in sorted(CACHE.glob("????-??-??.json")):
        r = read_json(path)
        day = r["day"]
        require(r["signature"]["source_sha256"] == index[day]["sha256"], "Local cache source differs from fixed index")
        require(r["signature"]["source_bytes"] == index[day]["size_bytes"], "Local cache source size differs")
        require(r["signature"]["engine_sha256"] == digest(ROOT / "experiment/online_counting.py"), "Local event engine changed")
        expected_rule = {"confirmation_vehicle_points": 3, "maximum_confirmation_gap_ms": 500,
                         "tracking_status": "TRACKING", "vehicle_class": "vehicle", "assumed_processing_latency_ms": 200}
        require(r["signature"]["rule"] == expected_rule, "Local cache rule/latency differs from frozen A3")
        for suffix, key in (("_events.csv.gz", "events_sha256"), ("_cycles.npy", "cycles_sha256")):
            require(digest(CACHE / f"{day}{suffix}") == r[key], "Local replay cache hash mismatch")
        cycles = np.load(CACHE / f"{day}_cycles.npy", mmap_mode="r")
        records[day], bounds[day] = r, (int(cycles[0]), int(cycles[-1]))

    @lru_cache(maxsize=4)
    def events_for(day):
        return pd.read_csv(CACHE / f"{day}_events.csv.gz", keep_default_na=False)

    rows = []
    compared, coverage_rejected = 0, 0
    for day in sorted(set(published.index.normalize())):
        key, previous = day.strftime("%Y-%m-%d"), (day-pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if key not in records or previous not in records:
            continue
        end = day + pd.Timedelta(days=1)
        low, high = int((day-pd.Timedelta(hours=1)).timestamp()*1000), int(end.timestamp()*1000)
        origins = published.index[(published.index >= day) & (published.index < end)]
        if not len(origins):
            continue
        parts, cycles = [], []
        for source_day, (left, right) in bounds.items():
            if left > high or right < low:
                continue
            frame = events_for(source_day)
            parts.append(frame.loc[frame.event_time_ms.ge(low) & frame.event_time_ms.lt(high)])
            c = np.load(CACHE / f"{source_day}_cycles.npy", mmap_mode="r")
            a, b = max(0, int(np.searchsorted(c, low))-1), int(np.searchsorted(c, high, side="right"))
            cycles.append(np.array(c[a:b]))
        events = pd.concat(parts, ignore_index=True)
        actual, audit = query_history_asof(events, np.unique(np.concatenate(cycles)), origins)
        expected = published.loc[origins, COUNTS]
        finite = actual.notna().to_numpy()
        np.testing.assert_array_equal(actual.to_numpy()[finite], expected.to_numpy()[finite])
        compared += int(finite.sum())
        coverage_rejected += int((~audit.history_proxy_eligible_at_t).sum())
        rows.append(audit)
    details = pd.concat(rows).sort_index() if rows else pd.DataFrame()
    return {"performed": bool(rows), "cached_source_days": len(records), "assessed_origins": len(details),
            "unassessed_published_origins": len(published)-len(details), "history_cells_compared": compared,
            "count_mismatches": 0, "coverage_rejected_origins": coverage_rejected,
            "full_half_year_asof_coverage_verified": False,
            "basis": "Selected-track occupied timestamp proxy with assumed 200ms latency; not actual heartbeat evidence",
            "details": details}


def verify_training_package(output=OUTPUT, audit_local=True):
    output = Path(output)
    require(output.resolve().is_relative_to((ROOT / "data/preprocessed").resolve()), "Handoff output must stay under data/preprocessed")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", {"complete": False, "verification_passed": False})
    solution = frozen_solution()
    grid = load_grid(solution)
    schema = read_json(DATA / "feature_schema.json")
    split = split_metadata(grid.index, solution)
    eligible = grid.valid_target.copy()
    for lag in solution["history_offsets_minutes"]:
        eligible &= pd.Series(grid.valid_target.reindex(grid.index-pd.Timedelta(minutes=lag), fill_value=False).to_numpy(), index=grid.index)
    eligible &= split.history_inside_split
    raw, unscaled, scaled, labels, source_files = {}, {}, {}, {}, {}
    membership = []
    for name in solution["splits"]:
        matrices = []
        for filename in (f"X_{name}_unscaled.csv.gz", f"X_{name}_standardized.csv.gz", f"y_{name}.csv.gz"):
            path = DATA / filename
            source_files[filename] = {"bytes": path.stat().st_size, "sha256": digest(path)}
            matrices.append(read_frame(path))
        x, z, y = matrices
        require(list(x.columns) == list(z.columns) == schema["selected_columns"], "Published feature order mismatch")
        require(list(y.columns) == TARGETS and x.index.equals(z.index) and x.index.equals(y.index), "Published X/y index or target order mismatch")
        require(all(np.isfinite(frame.to_numpy(float)).all() for frame in matrices), "Published matrices contain missing/non-finite values")
        require(split.loc[x.index, "split"].eq(name).all() and split.loc[x.index, "history_inside_split"].all(), "Published sample crosses split")
        expected = grid.index[eligible & split.split.eq(name)]
        require(x.index.equals(expected), "Published origin membership differs from archived quality profile")
        np.testing.assert_array_equal(y, grid.loc[y.index, TARGETS])
        raw[name] = recover_raw_inputs(x, grid)
        unscaled[name], scaled[name], labels[name] = x, z, y
        membership.extend(x.index)
    bundle = fit_main_processor(raw["train"])
    for key, value in schema.items():
        require(key in bundle and bundle[key] == value, f"Reconstructed upstream processor differs: {key}")
    bundle_path = output / "preprocessor.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    saved = joblib.load(bundle_path)
    for name in solution["splits"]:
        np.testing.assert_allclose(unscaled[name], transform_main(raw[name], saved, False), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(scaled[name], transform_main(raw[name], saved, True), rtol=1e-11, atol=1e-11)
        write_csv(output / f"inputs_{name}.csv.gz", raw[name])
    source_files["feature_schema.json"] = {"bytes": (DATA/"feature_schema.json").stat().st_size, "sha256": digest(DATA/"feature_schema.json")}
    local = audit_cached_history(pd.concat(unscaled.values()).sort_index()) if audit_local else {
        "performed": False, "reason": "Local cache audit explicitly skipped", "full_half_year_asof_coverage_verified": False}
    details = local.pop("details", None)
    if details is not None and len(details):
        write_csv(output / "available_cache_coverage_audit.csv.gz", details)
    report = {"status": "verified_upstream_archive_training_handoff", "upstream_revision": "7c2ef56",
              "source_directory": DATA.relative_to(ROOT).as_posix(), "retained_rows": len(membership),
              "split_rows": {k: len(v) for k, v in raw.items()}, "business_input_columns": len(RAW_COLUMNS),
              "model_feature_columns": len(schema["selected_columns"]), "target_columns": TARGETS,
              "target_mismatches": 0, "archived_membership_reproduced": True, "train_only_scaling_reproduced_all_splits": True,
              "processor_reconstructed_from": "Published unscaled training inputs; no raw half-year rebuild",
              "published_coverage_profile": "Retrospective archive valid_target masks; not an as-of detector health assertion",
              "local_asof_coverage_audit": local, "actual_live_reception_verified": False, "publication_selection_removed": False,
              "scope": "Reuse shared data, verify handoff, add availability API; no forecasting models trained",
              "holdout_note": "May participated in rule selection; June 1 and half-year EDA were inspected; June is not untouched blind data"}
    write_json(output / "quality_report.json", report)
    write_json(output / "feature_schema.json", schema)
    write_json(output / "published_files.json", source_files)
    manifest = {"complete": True, "verification_passed": True, "source_profile": "upstream_public_training_package",
                "implementation_sha256": implementation_digest(),
                "frozen_solution_sha256": digest(ROOT / "experiment/configs/data_timing_solution.json"),
                "source_files": source_files, "files": {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
                for p in sorted(output.iterdir()) if p.is_file() and p.name != "manifest.json"}}
    write_json(output / "manifest.json", manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def load_verified_handoff(output=OUTPUT):
    """Load a local reconstructed bundle only after artifact/source checks."""
    output = Path(output).resolve()
    manifest = read_json(output / "manifest.json")
    require(manifest.get("complete") and manifest.get("verification_passed"), "Handoff incomplete; run --stage verify")
    require(manifest["implementation_sha256"] == implementation_digest(), "Handoff implementation changed; rerun verification")
    require(manifest["frozen_solution_sha256"] == digest(ROOT / "experiment/configs/data_timing_solution.json"), "Frozen solution changed")
    for directory, entries in ((DATA.resolve(), manifest["source_files"]), (output, manifest["files"])):
        for name, expected in entries.items():
            path = (directory / name).resolve()
            require(path.is_relative_to(directory) and path.stat().st_size == expected["bytes"]
                    and digest(path) == expected["sha256"], f"Handoff/source hash mismatch: {name}")
    return read_json(output / "quality_report.json"), joblib.load(output / "preprocessor.joblib")
