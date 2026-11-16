"""Causal first-entry confirmation from per-point observations.

The returned reference fields use the full supplied track for diagnostics only.
They never participate in confirmation. Timestamp + assumed latency is a replay
model, not evidence of actual reception/publication time.
"""

import numpy as np
import pandas as pd

ARMS = ("north", "east", "south", "west")
CAUSAL_COLUMNS = ("object_id", "arm", "event_time_ms", "confirmed_at_ms", "available_at_ms")


def contains(x, y, polygon):
    """Match the established even-odd first-touch geometry, including its boundary convention."""
    inside = np.zeros(len(x), dtype=bool)
    for (x1, y1), (x2, y2) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return inside


def extract_track_events(frame, polygons, config):
    """One event per ID, using the first qualifying prefix at/after first entry.

    Rows must be complete tracks or deliberate time prefixes, ordered by ID/time.
    Confirmation freezes once committed; later classes never rewrite an event.
    Non-TRACKING observations and gaps reset the consecutive-vehicle run.
    """
    if frame.empty:
        return pd.DataFrame(columns=[*CAUSAL_COLUMNS, "reference_vehicle", "raw_last_ms"])
    ids = frame.object_id.to_numpy(dtype=np.int64)
    times = frame.timestamp_ms.to_numpy(dtype=np.int64)
    new_id = np.r_[True, ids[1:] != ids[:-1]]
    if np.any(ids[1:] < ids[:-1]) or np.any((~new_id[1:]) & (times[1:] <= times[:-1])):
        raise ValueError("Rows must have ascending IDs and strictly increasing per-ID timestamps")
    starts = np.flatnonzero(new_id)
    sizes = np.diff(np.r_[starts, len(frame)])
    group = np.repeat(np.arange(len(starts)), sizes)
    row = np.arange(len(frame), dtype=np.int64)
    tracking = frame.tracking_status.eq(config["tracking_status"]).to_numpy()
    vehicle = tracking & frame.object_class.eq(config["vehicle_class"]).to_numpy()
    gap = np.r_[0, np.diff(times)]
    reset = new_id | ~vehicle | ~np.r_[False, vehicle[:-1]] | (gap > config["maximum_confirmation_gap_ms"])
    run_start = np.maximum.accumulate(np.where(reset, row, 0))
    run_length = np.where(vehicle, row - run_start + 1, 0)

    x, y = frame.lon_deg.to_numpy(float), frame.lat_deg.to_numpy(float)
    arm_index = np.full(len(frame), -1, dtype=np.int8)
    hits = np.zeros(len(frame), dtype=np.int8)
    # Deterministic north/east/south/west priority matches the reference rule.
    for index in reversed(range(len(ARMS))):
        hit = tracking & contains(x, y, polygons[ARMS[index]])
        hits += hit
        arm_index[hit] = index
    sentinel = len(frame)
    entry_row = np.minimum.reduceat(np.where(arm_index >= 0, row, sentinel), starts)
    has_entry = entry_row < sentinel
    safe_entry = np.minimum(entry_row, sentinel - 1)
    eligible = (row >= entry_row[group]) & (run_length >= config["confirmation_vehicle_points"])
    confirm_row = np.minimum.reduceat(np.where(eligible, row, sentinel), starts)
    confirmed = has_entry & (confirm_row < sentinel)
    safe_confirm = np.minimum(confirm_row, sentinel - 1)
    n_tracking = np.add.reduceat(tracking.astype(np.int64), starts)
    n_vehicle = np.add.reduceat(vehicle.astype(np.int64), starts)
    # Full-track reference: never consumed by the causal event rule above.
    reference = n_vehicle > n_tracking / 2
    result = pd.DataFrame({
        "object_id": ids[starts],
        "arm": np.where(has_entry, np.array(ARMS)[np.maximum(arm_index[safe_entry], 0)], ""),
        "event_time_ms": np.where(has_entry, times[safe_entry], -1),
        "confirmed_at_ms": np.where(confirmed, times[safe_confirm], -1),
        "available_at_ms": np.where(confirmed, times[safe_confirm] + config["assumed_processing_latency_ms"], -1),
        "reference_vehicle": reference,
        "tracking_points": n_tracking,
        "vehicle_points": n_vehicle,
        "raw_first_ms": times[starts],
        "raw_last_ms": np.maximum.reduceat(times, starts),
        "ambiguous_first_entry": has_entry & (hits[safe_entry] > 1),
    })
    return result


def visible_events(events, origin_ms):
    """Return an immutable as-of view, excluding not-yet-confirmed events."""
    mask = events.available_at_ms.ge(0) & events.available_at_ms.le(origin_ms) & events.event_time_ms.lt(origin_ms)
    return events.loc[mask, list(CAUSAL_COLUMNS)].sort_values("object_id").reset_index(drop=True)


def count_index(events, latency_ms=None):
    """Index event-time buckets by sorted availability times for as-of queries."""
    selected = events.loc[events.confirmed_at_ms.ge(0)].copy()
    if latency_ms is not None:
        selected["available_at_ms"] = selected.confirmed_at_ms + latency_ms
    selected["bucket_ms"] = selected.event_time_ms // 900000 * 900000
    return {(int(bucket), arm): np.sort(part.available_at_ms.to_numpy(np.int64))
            for (bucket, arm), part in selected.groupby(["bucket_ms", "arm"], sort=False)}


def count_asof(index, bucket_ms, arm, origin_ms):
    return int(np.searchsorted(index.get((int(bucket_ms), arm), np.array([], dtype=np.int64)), origin_ms, side="right"))
