"""Replay eight local raw partitions under a fixed causal counting protocol."""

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
from experiment.online_counting import ARMS, extract_track_events, visible_events

COLUMNS = ["object_id", "timestamp_ms", "lon_deg", "lat_deg", "tracking_status", "object_class"]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def replay_checks(frame, events, polygons, config, budget):
    """Recompute real prefixes and corrupt future records; compare causal fields only."""
    checks = 0
    candidates = events.loc[events.confirmed_at_ms.ge(0)].head(budget)
    for event in candidates.itertuples(index=False):
        track = frame.loc[frame.object_id.eq(event.object_id)].copy()
        full = extract_track_events(track, polygons, config)
        boundary = (event.event_time_ms // 900000 + 1) * 900000
        origins = sorted(set([event.event_time_ms, event.confirmed_at_ms - 1,
                              event.available_at_ms - 1, event.available_at_ms, boundary - 1, boundary]))
        for origin in origins:
            prefix = extract_track_events(track.loc[track.timestamp_ms.le(origin)], polygons, config)
            pd.testing.assert_frame_equal(visible_events(full, origin), visible_events(prefix, origin), check_dtype=False)
            checks += 1
        origin = event.available_at_ms
        mutated = track.copy()
        future = mutated.timestamp_ms.gt(origin)
        # Categories are intentionally cast before adding a hypothetical future class.
        mutated["object_class"] = mutated.object_class.astype(str)
        mutated.loc[future, "object_class"] = "pedestrian"
        mutated.loc[future, ["lon_deg", "lat_deg"]] = 0.0
        pd.testing.assert_frame_equal(visible_events(full, origin),
                                      visible_events(extract_track_events(mutated, polygons, config), origin),
                                      check_dtype=False)
        checks += 1
    return checks, len(candidates)


def process_partition(path, destination, polygons, config, published):
    metadata_path = destination.with_suffix(".json")
    signature = {
        "source_sha256": sha256(path), "source_bytes": path.stat().st_size,
        "engine_sha256": sha256(ROOT / "experiment/online_counting.py"),
        "runner_sha256": sha256(__file__),
        "layout_sha256": sha256(ROOT / "data/raw/sitpet/layout/movement_relation_geofences.geojson"),
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
    }
    if signature["source_sha256"] != published["sha256"] or signature["source_bytes"] != published["size_bytes"]:
        raise ValueError(f"Published source index mismatch: {path.name}")
    if destination.exists() and metadata_path.exists():
        cached = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached["signature"] == signature and cached["events_sha256"] == sha256(destination):
            print(f"Cached: {path.name}", flush=True)
            return cached

    started = time.monotonic()
    parts, carry = [], None
    rows, prefix_checks, sampled_tracks = 0, 0, 0
    last_complete_id = None

    def consume(frame):
        nonlocal prefix_checks, sampled_tracks, last_complete_id
        if frame.empty:
            return
        if last_complete_id is not None and int(frame.object_id.iloc[0]) <= last_complete_id:
            raise ValueError("A track was split incorrectly or source ID order is not ascending")
        events = extract_track_events(frame, polygons, config)
        last_complete_id = int(frame.object_id.iloc[-1])
        if sampled_tracks < 12:
            count, sampled = replay_checks(frame, events, polygons, config, 12 - sampled_tracks)
            prefix_checks += count
            sampled_tracks += sampled
        parts.append(events)

    reader = pd.read_csv(path, usecols=COLUMNS, chunksize=config["chunksize"],
                         dtype={"object_id": "int64", "timestamp_ms": "int64",
                                "tracking_status": "category", "object_class": "category"})
    for number, chunk in enumerate(reader, 1):
        rows += len(chunk)
        frame = pd.concat([carry, chunk], ignore_index=True) if carry is not None else chunk
        ids = frame.object_id.to_numpy()
        if np.any(ids[1:] < ids[:-1]):
            raise ValueError(f"Source is not ordered by object_id: {path.name}")
        # Only the final ID can continue in the next chunk.
        split = int(np.searchsorted(ids, ids[-1], side="left"))
        consume(frame.iloc[:split])
        carry = frame.iloc[split:].copy()
        if number % 8 == 0:
            print(f"{path.name}: {rows:,} rows, {time.monotonic() - started:.1f}s", flush=True)
    if carry is not None:
        consume(carry)
    events = pd.concat(parts, ignore_index=True)
    if events.object_id.duplicated().any():
        raise ValueError("Duplicate event IDs after partition replay")
    events.to_csv(destination, index=False, compression={"method": "gzip", "mtime": 0})
    metadata = {"source": path.relative_to(ROOT).as_posix(), "raw_rows": rows,
                "unique_ids": len(events), "prefix_and_future_perturbation_checks": prefix_checks,
                "sampled_real_tracks": sampled_tracks,
                "signature": signature, "events_sha256": sha256(destination),
                "elapsed_seconds": round(time.monotonic() - started, 2)}
    write_json(metadata_path, metadata)
    print(f"Finished {path.name}: {rows:,} rows / {len(events):,} IDs / {prefix_checks} replay checks", flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiment/configs/online_counting_pilot.json")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["confirmation_vehicle_points"] < 1 or config["maximum_confirmation_gap_ms"] <= 0 or config["assumed_processing_latency_ms"] < 0:
        raise ValueError("Invalid causal confirmation configuration")
    output = ROOT / config["output_directory"]
    if not output.resolve().is_relative_to((ROOT / "experiment/work").resolve()):
        raise ValueError("Pilot output must remain in the separate ignored preprocessing directory")
    cache = output / "partitions"
    cache.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(config["source_partition_start"], config["source_partition_end_exclusive"], inclusive="left")
    sources = []
    for day in dates:
        name = f"tracks_{day:%Y-%m-%d}.csv.gz"
        candidates = [ROOT / "data/raw/sitpet/tracks" / name, ROOT / "experiment/raw" / name]
        found = next((path for path in candidates if path.is_file()), None)
        if found is None:
            raise FileNotFoundError("Missing pilot source; run experiment/download_sources.py --group v1")
        sources.append(found)
    features = json.loads((ROOT / "data/raw/sitpet/layout/movement_relation_geofences.geojson").read_text(encoding="utf-8"))["features"]
    polygons = {arm: np.array(next(f for f in features if f["properties"]["name"] == arm + "_in")["geometry"]["coordinates"][0]) for arm in ARMS}
    index = {entry["name"]: entry for entry in json.loads((ROOT / "data/processed/sitpet_v1_1/raw_tracks_index.json").read_text(encoding="utf-8"))}
    write_json(output / "frozen_protocol.json", config)
    metadata = [process_partition(path, cache / (path.stem + "_events.csv.gz"), polygons, config, index[path.name]) for path in sources]
    write_json(output / "extraction_manifest.json", {"partitions": metadata, "raw_rows": sum(m["raw_rows"] for m in metadata),
               "prefix_checks": sum(m["prefix_and_future_perturbation_checks"] for m in metadata)})
    if not args.extract_only:
        from experiment.online_pilot_evaluation import evaluate
        evaluate(ROOT, output, config)


if __name__ == "__main__":
    main()
