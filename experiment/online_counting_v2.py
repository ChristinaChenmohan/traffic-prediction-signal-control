"""Candidate confirmation rules; all votes and duration checks use prefixes only."""

import numpy as np
import pandas as pd

from .online_counting import extract_track_events


def extract_candidate_events(frame, polygons, config):
    baseline_config = {**config, "confirmation_vehicle_points": 3}
    result = extract_track_events(frame, polygons, baseline_config)
    if frame.empty:
        for rule in config["rules"]:
            result[f"confirmed_at_ms_{rule['name']}"] = pd.Series(dtype="int64")
            result[f"available_at_ms_{rule['name']}"] = pd.Series(dtype="int64")
        return result
    ids = frame.object_id.to_numpy(np.int64)
    times = frame.timestamp_ms.to_numpy(np.int64)
    new_id = np.r_[True, ids[1:] != ids[:-1]]
    starts = np.flatnonzero(new_id)
    group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(frame)]))
    row = np.arange(len(frame), dtype=np.int64)
    tracking = frame.tracking_status.eq(config["tracking_status"]).to_numpy()
    vehicle = tracking & frame.object_class.eq(config["vehicle_class"]).to_numpy()
    gap = np.r_[0, np.diff(times)]
    reset = new_id | ~vehicle | ~np.r_[False, vehicle[:-1]] | (gap > config["maximum_confirmation_gap_ms"])
    run_start = np.maximum.accumulate(np.where(reset, row, 0))
    run_points = np.where(vehicle, row - run_start + 1, 0)
    run_elapsed = times - times[run_start]
    tracking_sum = np.cumsum(tracking, dtype=np.int64)
    vehicle_sum = np.cumsum(vehicle, dtype=np.int64)
    prefix_tracking = tracking_sum - (tracking_sum[starts] - tracking[starts])[group]
    prefix_vehicle = vehicle_sum - (vehicle_sum[starts] - vehicle[starts])[group]
    prefix_share = np.divide(prefix_vehicle, prefix_tracking, out=np.zeros(len(frame)), where=prefix_tracking > 0)
    entry = result.event_time_ms.to_numpy(np.int64)
    after_entry = (entry[group] >= 0) & (times >= entry[group])
    sentinel = len(frame)
    for rule in config["rules"]:
        eligible = (after_entry & (run_points >= rule["points"]) & (run_elapsed >= rule["minimum_run_ms"])
                    & (prefix_share >= rule["minimum_prefix_vehicle_share"]))
        first = np.minimum.reduceat(np.where(eligible, row, sentinel), starts)
        confirmed = first < sentinel
        safe = np.minimum(first, sentinel - 1)
        result[f"confirmed_at_ms_{rule['name']}"] = np.where(confirmed, times[safe], -1)
        result[f"available_at_ms_{rule['name']}"] = np.where(confirmed, times[safe] + config["assumed_processing_latency_ms"], -1)
        result[f"prefix_vehicle_share_at_confirmation_{rule['name']}"] = np.where(confirmed, prefix_share[safe], np.nan)
    # This assertion protects exact compatibility with v1 A3, without using
    # reference classes or future votes to determine any candidate event.
    np.testing.assert_array_equal(result.confirmed_at_ms, result.confirmed_at_ms_A3)
    labels = ("vehicle", "two-wheeler", "pedestrian", "misc")
    counts = np.column_stack([np.add.reduceat((tracking & frame.object_class.eq(label).to_numpy()).astype(np.int64), starts) for label in labels])
    result["reference_dominant_class"] = np.where(counts.sum(axis=1) > 0, np.array(labels)[counts.argmax(axis=1)], "unclassified")
    return result.drop(columns=["confirmed_at_ms", "available_at_ms"])


def events_for_rule(frame, name, latency_ms=None):
    common = [c for c in frame.columns if not c.startswith(("confirmed_at_ms_", "available_at_ms_", "prefix_vehicle_share_at_confirmation_"))]
    output = frame[common].copy()
    output["confirmed_at_ms"] = frame[f"confirmed_at_ms_{name}"].to_numpy()
    output["available_at_ms"] = frame[f"available_at_ms_{name}"].to_numpy()
    if latency_ms is not None:
        output["available_at_ms"] = np.where(output.confirmed_at_ms.ge(0), output.confirmed_at_ms + latency_ms, -1)
    return output
