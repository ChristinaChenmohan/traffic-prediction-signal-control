"""Extract frozen A3 events into verified, restartable daily partitions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.run_march_validation import DATA, MISSING, PROTOCOL, scan
from .pipeline import ROOT, file_hash, require, write_json

SOLUTION_PATH = ROOT / "experiment/configs/data_timing_solution.json"
DEFAULT_CACHE = ROOT / "experiment/work/a3_half_year/partitions"
INDEX_PATH = DATA / "raw_tracks_index.json"


def frozen_solution():
    solution = json.loads(SOLUTION_PATH.read_text(encoding="utf-8"))
    rule = solution["vehicle_rule"]
    expected = {"confirmation_vehicle_points": 3, "maximum_confirmation_gap_ms": 500,
                "tracking_status": "TRACKING", "vehicle_class": "vehicle"}
    require(rule["name"] == "A3" and rule["commit_once_per_object_id"], "Expected the frozen A3 rule")
    require(all(rule[k] == PROTOCOL[k] == value for k, value in expected.items()),
            "The frozen A3 configuration differs from the validated counter")
    require(solution["archive_replay_assumed_processing_latency_ms"]
            == PROTOCOL["assumed_processing_latency_ms"] == 200, "Expected the frozen 200 ms delay")
    return solution


def published_index(solution):
    entries = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    start, end = solution["splits"]["train"][0], solution["splits"]["test"][1]
    days = pd.date_range(start, end, freq="D", inclusive="left").strftime("%Y-%m-%d").tolist()
    require([entry["date_utc"] for entry in entries] == days, "Incomplete daily source index")
    return entries


def locate_raw(entry, directories):
    for directory in directories:
        path = directory / entry["name"]
        if path.is_file() and path.stat().st_size == entry["size_bytes"]:
            return path
    raise FileNotFoundError(f'Missing verified-size source candidate for {entry["name"]}')


def engine_receipt():
    return {path.relative_to(ROOT).as_posix(): file_hash(path) for path in (
        Path(__file__),
        ROOT / "experiment/online_counting.py",
        ROOT / "experiment/run_march_validation.py",
        ROOT / "experiment/reports/v1/frozen_protocol.json",
        ROOT / "data/raw/sitpet/layout/movement_relation_geofences.geojson",
        SOLUTION_PATH,
    )}


def load_receipt(cache, entry, engine):
    stem = cache / entry["date_utc"]
    receipt_path, events_path = stem.with_suffix(".json"), stem.with_suffix(".npz")
    if not receipt_path.is_file() or not events_path.is_file():
        return None
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt.get("source_sha256") == entry["sha256"] and receipt.get("engine") == engine
            and receipt.get("partition_sha256") == file_hash(events_path)):
        return receipt
    return None


def extract_day(cache, entry, path, engine):
    day = entry["date_utc"]
    receipt = load_receipt(cache, entry, engine)
    if receipt is not None:
        return receipt, True
    rng = np.random.default_rng(int(day.replace("-", "")))
    events, ids, rows, checked = scan(path, entry["sha256"], rng)
    require(rows > 0 and checked > 0, f"Raw replay or prefix audits missing for {day}")
    columns = {
        "object_id": events.id.to_numpy(np.int64),
        "event_time_ms": events.enter.to_numpy(np.int64),
        "arm": events.arm.to_numpy(np.int8),
        "confirmed_at_ms": events.confirm.where(events.confirm.ne(MISSING), -1).to_numpy(np.int64),
        "available_at_ms": events.available.where(events.available.ne(MISSING), -1).to_numpy(np.int64),
        "reference_vehicle": events.reference.to_numpy(bool),
        "raw_ids": ids.astype(np.int64, copy=False),
    }
    archive = cache / f"{day}.npz"
    temporary = cache / f"{day}.{os.getpid()}.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **columns)
    os.replace(temporary, archive)
    receipt = {"date": day, "source": entry["name"], "source_bytes": entry["size_bytes"],
               "source_sha256": entry["sha256"], "engine": engine,
               "partition_sha256": file_hash(archive), "raw_rows": rows, "raw_track_ids": len(ids),
               "inlet_events": len(events), "real_prefix_checks": checked}
    write_json(temporary, receipt)
    os.replace(temporary, cache / f"{day}.json")
    return receipt, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, action="append", required=True)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    require(args.workers >= 1, "At least one worker is required")
    solution = frozen_solution()
    entries = published_index(solution)
    paths = [locate_raw(entry, args.raw_dir).resolve() for entry in entries]
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    engine = engine_receipt()
    print(f"Replaying {len(entries)} raw partitions using {args.workers} workers.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(extract_day, cache, entry, path, engine)
                   for entry, path in zip(entries, paths)]
        for done, future in enumerate(as_completed(futures), 1):
            receipt, cached = future.result()
            print(f'{done}/{len(entries)} {receipt["date"]}: {receipt["raw_rows"]:,} rows, '
                  f'{receipt["inlet_events"]:,} inlet events{" (cached)" if cached else ""}', flush=True)


if __name__ == "__main__":
    main()
