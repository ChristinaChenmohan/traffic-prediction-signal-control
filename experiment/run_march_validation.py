"""Replay the frozen A3 rule on independent SIT-PET dates."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from .online_counting import ARMS, extract_track_events

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/sitpet_v1_1"
MISSING = np.iinfo(np.int64).max
BIN = 15 * 60_000
PROTOCOL = json.loads((ROOT / "experiment/reports/v1/frozen_protocol.json").read_text(encoding="utf-8"))
DELAY = PROTOCOL["assumed_processing_latency_ms"]
LAYOUT = ROOT / "data/raw/sitpet/layout/movement_relation_geofences.geojson"
POLYGONS = {
    feature["properties"]["name"][:-3]: np.array(feature["geometry"]["coordinates"][0])
    for feature in json.loads(LAYOUT.read_text(encoding="utf-8"))["features"]
    if feature["properties"]["name"].endswith("_in")
}
COLS = ["object_id", "timestamp_ms", "lon_deg", "lat_deg", "tracking_status", "object_class"]


def group_starts(ids):
    return np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]


def visible_counts(available, arm, cutoff, size):
    return np.bincount(arm[available <= cutoff], minlength=size)


def summarize(block):
    official = extract_track_events(block, POLYGONS, PROTOCOL)
    starts = group_starts(block.object_id.to_numpy(np.int64))
    ends = np.r_[starts[1:], len(block)]
    included = official.event_time_ms.ge(0).to_numpy()
    events = official.loc[included]
    return pd.DataFrame({
        "id": events.object_id.to_numpy(np.int64), "enter": events.event_time_ms.to_numpy(np.int64),
        "arm": pd.Categorical(events.arm, categories=ARMS).codes,
        "confirm": events.confirmed_at_ms.where(events.confirmed_at_ms.ge(0), MISSING).to_numpy(),
        "available": events.available_at_ms.where(events.available_at_ms.ge(0), MISSING).to_numpy(),
        "reference": events.reference_vehicle.to_numpy(bool),
        "left": starts[included], "right": ends[included],
    }), official.object_id.to_numpy(np.int64)


def audit_prefix(block, events, rng):
    valid = events.confirm != MISSING
    late = valid & events.available.gt((events.enter // BIN + 1) * BIN)
    groups = [valid & events.reference, late, valid & ~events.reference, ~valid & events.reference]
    checked = 0
    for group in groups:
        options = events.index[group].to_numpy()
        if not len(options):
            continue
        e = events.loc[int(rng.choice(options))]
        track = block.iloc[int(e.left):int(e.right)]
        available = int(e.available)
        cutoffs = {int(e.enter) + DELAY - 1, (int(e.enter) // BIN + 1) * BIN}
        if available < MISSING:
            cutoffs.update([available-1, available])
        for cutoff in sorted(cutoffs):
            seen = track.timestamp_ms.le(cutoff - DELAY)
            expected = (int(e.enter), int(e.arm), available) if available <= cutoff else None
            perturbed = track.copy()
            perturbed.loc[~seen, ["tracking_status", "object_class", "lon_deg", "lat_deg"]] = [
                "TRACKING", "vehicle", 0., 0.
            ]
            for replay in (track.loc[seen], perturbed):
                result = None
                if len(replay):
                    observed, _ = summarize(replay)
                    observed = observed[observed.available.le(cutoff)]
                    if len(observed):
                        row = observed.iloc[0]
                        result = (int(row.enter), int(row.arm), int(row.available))
                assert result == expected, (int(e.id), cutoff, result, expected)
                checked += 1
    return checked


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan(path, expected_sha, rng):
    assert file_hash(path) == expected_sha, path
    rows, checked = 0, 0
    events, ids = [], []
    carry = None
    previous_id = -1

    def save_block(block):
        nonlocal checked, previous_id
        if block.empty:
            return
        object_ids = block.object_id.to_numpy()
        assert object_ids[0] > previous_id and (object_ids[1:] >= object_ids[:-1]).all()
        previous_id = int(object_ids[-1])
        found, grouped = summarize(block)
        checked += audit_prefix(block, found, rng)
        ids.append(grouped)
        events.append(found.drop(columns=["left", "right"]))

    for block in pd.read_csv(path, usecols=COLS, chunksize=1_000_000):
        rows += len(block)
        if block.timestamp_ms.dtype != np.int64:
            times = block.timestamp_ms.to_numpy()
            assert np.isfinite(times).all() and (times == np.floor(times)).all(), path
            block["timestamp_ms"] = times.astype(np.int64)
        if carry is not None:
            block = pd.concat([carry, block], ignore_index=True)
        object_ids = block.object_id.to_numpy()
        last_start = np.searchsorted(object_ids, object_ids[-1], side="left")
        save_block(block.iloc[:last_start])
        carry = block.iloc[last_start:].copy()
    assert carry is not None
    save_block(carry)
    return pd.concat(events, ignore_index=True), np.concatenate(ids), rows, checked


def errors(prediction, target):
    delta = prediction - target
    return {"mae": float(np.abs(delta).mean()), "rmse": float(np.square(delta).mean()**.5)}


def verify_run(start, days, raw_dirs):
    end = start + pd.Timedelta(days=days)
    first = start - pd.Timedelta(days=1)
    raw_index = {x["date_utc"]: x for x in json.loads((DATA / "raw_tracks_index.json").read_text())}
    rng = np.random.default_rng(20250310)
    raw_info, all_events, all_ids = [], [], []
    for partition in pd.date_range(first, end - pd.Timedelta(days=1), freq="D"):
        day = partition.strftime("%Y-%m-%d")
        indexed = raw_index[day]
        paths = [folder / indexed["name"] for folder in raw_dirs]
        path = next(path for path in paths if path.is_file() and path.stat().st_size == indexed["size_bytes"])
        events, ids, rows, checked = scan(path, indexed["sha256"], rng)
        raw_info.append({"date": day, "rows": rows, "sha256": indexed["sha256"], "prefix_checks": checked})
        all_events.append(events)
        all_ids.append(ids)
        print(day, f"{rows:,} rows", f"{len(events):,} entries", f"{checked:,} prefix checks", flush=True)
    ids = np.concatenate(all_ids)
    assert len(np.unique(ids)) == len(ids)
    events = pd.concat(all_events, ignore_index=True)
    origin_ms = start.value // 1_000_000
    end_ms = end.value // 1_000_000
    bins = (days * 24 * 4) + 5
    grid_start = origin_ms - 5 * BIN
    events = events.loc[events.enter.ge(grid_start) & events.enter.lt(end_ms)].copy()
    ebin = ((events.enter - grid_start) // BIN).to_numpy()
    arm = events.arm.to_numpy()
    reference = events.reference.to_numpy()
    confirmed = events.confirm.ne(MISSING).to_numpy()
    enter = events.enter.to_numpy()
    confirm = events.confirm.to_numpy()
    close = grid_start + (ebin + 1) * BIN
    count_index = ebin * len(ARMS) + arm

    def count(mask):
        return np.bincount(count_index[mask], minlength=bins * len(ARMS)).reshape(bins, len(ARMS))

    archive = pd.read_csv(DATA / "traffic_weather_15min.csv.gz", parse_dates=["origin_timestamp_utc"])
    archive = archive.set_index("origin_timestamp_utc")
    index = pd.date_range(pd.to_datetime(grid_start, unit="ms", utc=True),
                          periods=bins, freq="15min")
    week = archive.loc[index]
    raw_columns = [f"{arm}_first_touch" for arm in ARMS]
    reference_counts = count(reference)
    raw_reference = week[raw_columns].to_numpy()
    mismatches = int((reference_counts != raw_reference).sum())
    assert mismatches == 0, mismatches

    eligible = archive.valid_target.copy()
    for lag in range(1, 6):
        eligible &= archive.valid_target.shift(lag, fill_value=False)
    origins = np.flatnonzero(eligible.loc[index].to_numpy() & (np.arange(bins) >= 5))
    assert len(origins)
    target = raw_reference[origins]
    buffered = raw_reference[origins-2]
    immediate = raw_reference[origins-1]
    available = events.available.to_numpy()
    asof_counts = visible_counts(available, count_index, close, bins * len(ARMS))
    asof = asof_counts.reshape(bins, len(ARMS))[origins-1]
    latest_visible = np.full(bins, -1, dtype=np.int64)
    used = confirmed & (available <= close)
    np.maximum.at(latest_visible, ebin[used], available[used])
    origin_close = grid_start + origins * BIN
    late_windows = int((latest_visible[origins-1] > origin_close).sum())
    assert late_windows == 0

    enter_scope = enter >= origin_ms
    e_valid = week.valid_target.to_numpy(copy=True)
    e_valid[:5] = False
    differences = count(confirmed) - reference_counts
    compare_scope = confirmed & enter_scope
    delay_s = (confirm[compare_scope] - enter[compare_scope]) / 1000
    result = {
        "utc_start": start.strftime("%Y-%m-%d"), "utc_end_exclusive": end.strftime("%Y-%m-%d"),
        "tracking_streak": "entry_all_rows", "confirmation_points": PROTOCOL["confirmation_vehicle_points"],
        "processing_delay_ms": DELAY,
        "raw": raw_info, "raw_rows": sum(x["rows"] for x in raw_info),
        "probe_checks": sum(x["prefix_checks"] for x in raw_info), "reference_count_mismatches": mismatches,
        "common_origins": int(len(origins)), "late_input_windows": late_windows,
        "archive_immediate_late_windows": int((week.last_counted_track_end_ms.to_numpy()[origins-1] > origin_close).sum()),
        "valid_target_bins": int(e_valid.sum()),
        "counts": {
            "reference": int((reference & enter_scope).sum()),
            "confirmed": int(compare_scope.sum()), "shared": int((compare_scope & reference).sum()),
            "confirmed_only": int((compare_scope & ~reference).sum()),
            "reference_only": int((reference & ~confirmed & enter_scope).sum()),
        },
        "confirmation_delay_s": dict(zip(["median", "p95", "p99", "max"],
                                          np.quantile(delay_s, [.5, .95, .99, 1.]).tolist())),
        "availability_delay_s": dict(zip(["median", "p95", "p99", "max"],
                                          np.quantile(delay_s+DELAY/1000, [.5, .95, .99, 1.]).tolist())),
        "late_after_own_bucket": int((compare_scope & (available > close)).sum()),
        "valid_bin_count_mae": float(np.abs(differences[e_valid]).mean()),
        "valid_bin_count_signed_mean": dict(zip(ARMS, differences[e_valid].mean(axis=0).tolist())),
        "metrics": {"archive_immediate": errors(immediate, target), "buffered": errors(buffered, target),
                    "scheme_a": errors(asof, target)},
        "by_direction": {arm: {"buffered": errors(buffered[:, i], target[:, i]),
                               "scheme_a": errors(asof[:, i], target[:, i])} for i, arm in enumerate(ARMS)},
        "by_day": {},
    }
    event_dates = pd.to_datetime(enter, unit="ms", utc=True).strftime("%Y-%m-%d")
    for day in index[origins].strftime("%Y-%m-%d").unique():
        mask = index[origins].strftime("%Y-%m-%d") == day
        events_on_day = enter_scope & (event_dates == day)
        valid_day = e_valid & (index.strftime("%Y-%m-%d") == day)
        count_delta = differences[valid_day]
        result["by_day"][day] = {
            "origins": int(mask.sum()), "confirmed": int((confirmed & events_on_day).sum()),
            "late_after_own_bucket": int((confirmed & events_on_day & (available > close)).sum()),
            "valid_bin_count_mae": float(np.abs(count_delta).mean()),
            "buffered": errors(buffered[mask], target[mask]), "scheme_a": errors(asof[mask], target[mask]),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="UTC date of first evaluation day")
    parser.add_argument("--days", type=int, choices=range(5, 8), default=7)
    parser.add_argument("--raw-dir", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify_run(pd.Timestamp(args.start, tz="UTC"), args.days, args.raw_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("counts", "confirmation_delay_s",
                                                  "metrics", "common_origins", "late_after_own_bucket")}, indent=2))
