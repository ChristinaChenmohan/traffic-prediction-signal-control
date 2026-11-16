"""Targeted raw-prefix audits for late confirmations and reference disagreements."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment.online_counting import ARMS, extract_track_events, visible_events


def main():
    config = json.loads((ROOT / "experiment/configs/online_counting_pilot.json").read_text(encoding="utf-8"))
    output = ROOT / config["output_directory"]
    features = json.loads((ROOT / "data/raw/sitpet/layout/movement_relation_geofences.geojson").read_text(encoding="utf-8"))["features"]
    polygons = {arm: np.array(next(f for f in features if f["properties"]["name"] == arm + "_in")["geometry"]["coordinates"][0]) for arm in ARMS}
    evidence, categories = [], {}
    total_rows_read = 0
    for cached in sorted((output / "partitions").glob("*_events.csv.gz")):
        records = pd.read_csv(cached)
        entry = records.event_time_ms.ge(0)
        confirmed = records.confirmed_at_ms.ge(0)
        boundary = (records.event_time_ms // 900000 + 1) * 900000
        selections = {
            "confirmed_across_bucket_boundary": records.loc[entry & confirmed & records.available_at_ms.gt(boundary)].head(4),
            "confirmed_reference_disagreement": records.loc[entry & confirmed & ~records.reference_vehicle].head(4),
            "reference_vehicle_not_confirmed": records.loc[entry & ~confirmed & records.reference_vehicle].head(4),
            "long_confirmation_delay": records.loc[entry & confirmed].assign(delay=records.confirmed_at_ms - records.event_time_ms).nlargest(4, "delay"),
            "ordinary_confirmed_vehicle": records.loc[entry & confirmed & records.reference_vehicle].head(4),
        }
        chosen = {}
        for category, selected in selections.items():
            categories[category] = categories.get(category, 0) + len(selected)
            for identifier in selected.object_id:
                chosen.setdefault(int(identifier), []).append(category)
        if not chosen:
            continue
        source_name = cached.name.removesuffix("_events.csv.gz") + ".gz"
        source = ROOT / "data/raw/sitpet/tracks" / source_name
        if not source.is_file():
            source = ROOT / "experiment/raw" / source_name
        pieces, rows = [], 0
        for chunk in pd.read_csv(source, usecols=["object_id", "timestamp_ms", "lon_deg", "lat_deg", "tracking_status", "object_class"],
                                 chunksize=config["chunksize"]):
            rows += len(chunk)
            selected = chunk.loc[chunk.object_id.isin(chosen)]
            if not selected.empty:
                pieces.append(selected)
            if int(chunk.object_id.iloc[-1]) > max(chosen):
                break
        total_rows_read += rows
        sample = pd.concat(pieces, ignore_index=True)
        if set(sample.object_id) != set(chosen):
            raise AssertionError("Selected raw tracks were not found")
        checks = 0
        for identifier, track in sample.groupby("object_id", sort=False):
            full = extract_track_events(track, polygons, config)
            event = full.iloc[0]
            boundary = (int(event.event_time_ms) // 900000 + 1) * 900000
            origins = {int(event.event_time_ms), boundary - 1, boundary,
                       int(event.raw_last_ms) + config["assumed_processing_latency_ms"]}
            if event.confirmed_at_ms >= 0:
                origins.update([int(event.confirmed_at_ms) - 1, int(event.available_at_ms) - 1, int(event.available_at_ms)])
            for origin in sorted(origins):
                received = track.timestamp_ms + config["assumed_processing_latency_ms"] <= origin
                prefix = extract_track_events(track.loc[received], polygons, config)
                pd.testing.assert_frame_equal(visible_events(full, origin), visible_events(prefix, origin), check_dtype=False)
                changed = track.copy()
                changed.loc[~received, "object_class"] = "pedestrian"
                changed.loc[~received, ["lon_deg", "lat_deg"]] = 0.0
                pd.testing.assert_frame_equal(visible_events(full, origin),
                                              visible_events(extract_track_events(changed, polygons, config), origin), check_dtype=False)
                checks += 2
                evidence.append({"source": source_name, "object_id": int(identifier), "categories": ";".join(chosen[int(identifier)]),
                                 "origin_ms": origin, "prefix_and_unreceived_perturbation_passed": True})
        print(f"Audited {source_name}: {len(chosen)} targeted tracks, {checks} checks", flush=True)
    evidence_table = pd.DataFrame(evidence)
    evidence_table.to_csv(output / "targeted_replay_cases.csv.gz", index=False, compression="gzip")
    result = {"unique_tracks": int(evidence_table[["source", "object_id"]].drop_duplicates().shape[0]),
              "checks": len(evidence) * 2, "failed": 0, "sampled_categories": categories,
              "raw_rows_read_in_additional_audit": total_rows_read,
              "prefix_rule": "Only observations whose timestamp + assumed processing latency <= origin are received",
              "engine_sha256": hashlib.sha256((ROOT / "experiment/online_counting.py").read_bytes()).hexdigest()}
    (output / "targeted_replay_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
