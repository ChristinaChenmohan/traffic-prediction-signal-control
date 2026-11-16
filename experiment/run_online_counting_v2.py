"""Extract fixed v2 rules once per raw partition, preserving the original pilot."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment.online_counting import ARMS, visible_events
from experiment.online_counting_v2 import extract_candidate_events, events_for_rule


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def process(path, cache, polygons, config, expected):
    destination = cache / (path.name.removesuffix(".csv.gz") + "_events.csv.gz")
    sidecar = destination.with_suffix(".json")
    signature = {"source_sha256": digest(path), "source_bytes": path.stat().st_size,
                 "engine_v1_sha256": digest(ROOT / "experiment/online_counting.py"),
                 "engine_v2_sha256": digest(ROOT / "experiment/online_counting_v2.py"),
                 "runner_sha256": digest(__file__),
                 "layout_sha256": digest(ROOT / "data/raw/sitpet/layout/movement_relation_geofences.geojson"),
                 "protocol_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()}
    if signature["source_sha256"] != expected["sha256"] or signature["source_bytes"] != expected["size_bytes"]:
        raise ValueError("Source integrity failure: " + path.name)
    if sidecar.exists() and destination.exists():
        previous = json.loads(sidecar.read_text(encoding="utf-8"))
        if previous["signature"] == signature and previous["events_sha256"] == digest(destination):
            print("Cached v2:", path.name, flush=True)
            return previous
    started = time.monotonic()
    parts, carry, rows, last_id = [], None, 0, None
    checks, audited_ids = 0, set()
    quotas = {name: 0 for name in ("ordinary", "reference_disagreement", "across_bucket", "rule_changed", "long_delay")}

    def consume(frame):
        nonlocal last_id, checks
        if frame.empty:
            return
        if last_id is not None and int(frame.object_id.iloc[0]) <= last_id:
            raise ValueError("Track split across consumed batches")
        wide = extract_candidate_events(frame, polygons, config)
        last_id = int(frame.object_id.iloc[-1])
        confirmed = wide.confirmed_at_ms_A3.ge(0)
        masks = {
            "ordinary": confirmed & wide.reference_vehicle,
            "reference_disagreement": confirmed & ~wide.reference_vehicle,
            "across_bucket": confirmed & wide.available_at_ms_A3.gt((wide.event_time_ms // 900000 + 1) * 900000),
            "rule_changed": confirmed & wide.confirmed_at_ms_B10.ne(wide.confirmed_at_ms_A3),
            "long_delay": confirmed & (wide.confirmed_at_ms_A3 - wide.event_time_ms).gt(1000),
        }
        for category, mask in masks.items():
            for record in wide.loc[mask].head(2 - quotas[category]).itertuples(index=False):
                quotas[category] += 1
                if record.object_id in audited_ids:
                    continue
                audited_ids.add(record.object_id)
                track = frame.loc[frame.object_id.eq(record.object_id)].copy()
                full = extract_candidate_events(track, polygons, config)
                origins = {record.event_time_ms, (record.event_time_ms // 900000 + 1) * 900000}
                for rule in config["rules"]:
                    available = int(full[f"available_at_ms_{rule['name']}"].iloc[0])
                    if available >= 0:
                        origins.update((available - 1, available))
                for origin in sorted(origins):
                    received = track.timestamp_ms + config["assumed_processing_latency_ms"] <= origin
                    prefix = extract_candidate_events(track.loc[received], polygons, config)
                    altered = track.copy()
                    altered["object_class"] = altered.object_class.astype(str)
                    altered.loc[~received, "object_class"] = "pedestrian"
                    altered.loc[~received, ["lon_deg", "lat_deg"]] = 0.0
                    changed = extract_candidate_events(altered, polygons, config)
                    for rule in config["rules"]:
                        name = rule["name"]
                        expected_view = visible_events(events_for_rule(full, name), origin)
                        pd.testing.assert_frame_equal(expected_view, visible_events(events_for_rule(prefix, name), origin), check_dtype=False)
                        pd.testing.assert_frame_equal(expected_view, visible_events(events_for_rule(changed, name), origin), check_dtype=False)
                        checks += 2
        parts.append(wide)

    reader = pd.read_csv(path, chunksize=config["chunksize"],
                         usecols=["object_id", "timestamp_ms", "lon_deg", "lat_deg", "tracking_status", "object_class"],
                         dtype={"object_id": "int64", "timestamp_ms": "int64", "tracking_status": "category", "object_class": "category"})
    for number, chunk in enumerate(reader, 1):
        rows += len(chunk)
        frame = pd.concat([carry, chunk], ignore_index=True) if carry is not None else chunk
        ids = frame.object_id.to_numpy()
        if np.any(ids[1:] < ids[:-1]):
            raise ValueError("Source must be ordered by ID")
        split = int(np.searchsorted(ids, ids[-1]))
        consume(frame.iloc[:split])
        carry = frame.iloc[split:].copy()
        if number % 12 == 0:
            print(f"V2 {path.name}: {rows:,} rows / {time.monotonic()-started:.1f}s", flush=True)
    if carry is not None:
        consume(carry)
    events = pd.concat(parts, ignore_index=True)
    if events.object_id.duplicated().any():
        raise ValueError("Duplicate IDs")
    events.to_csv(destination, index=False, compression={"method": "gzip", "mtime": 0})
    metadata = {"source": path.relative_to(ROOT).as_posix(), "raw_rows": rows, "ids": len(events),
                "prefix_and_future_perturbation_checks": checks, "audited_track_ids": len(audited_ids),
                "case_categories": quotas, "signature": signature, "events_sha256": digest(destination)}
    save_json(sidecar, metadata)
    print(f"Finished v2 {path.name}: {rows:,} rows; {checks} temporal checks", flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-only", action="store_true")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    config = json.loads((ROOT / "experiment/configs/online_counting_v2.json").read_text(encoding="utf-8"))
    output = ROOT / config["output_directory"]
    if not output.resolve().is_relative_to((ROOT / "experiment/work").resolve()):
        raise ValueError("Invalid isolated experiment output")
    cache = output / "partitions"
    cache.mkdir(parents=True, exist_ok=True)
    features = json.loads((ROOT / "data/raw/sitpet/layout/movement_relation_geofences.geojson").read_text(encoding="utf-8"))["features"]
    polygons = {arm: np.array(next(f for f in features if f["properties"]["name"] == arm + "_in")["geometry"]["coordinates"][0]) for arm in ARMS}
    index = {entry["name"]: entry for entry in json.loads((ROOT / "data/processed/sitpet_v1_1/raw_tracks_index.json").read_text(encoding="utf-8"))}
    dates = config["existing_source_dates"] + ([] if args.existing_only else config["new_source_dates"])
    metadata = []
    save_json(output / "frozen_protocol.json", config)
    for day in dates:
        name = f"tracks_{day}.csv.gz"
        candidates = [ROOT / "data/raw/sitpet/tracks" / name, ROOT / "experiment/raw" / name]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError("Predeclared source is not yet available: " + name)
        metadata.append(process(path, cache, polygons, config, index[name]))
    save_json(output / ("extraction_existing.json" if args.existing_only else "extraction_manifest.json"), {"partitions": metadata})
    if not args.extract_only:
        from experiment.online_v2_evaluation import evaluate
        evaluate(ROOT, output, config, include_new_dates=not args.existing_only)


if __name__ == "__main__":
    main()
