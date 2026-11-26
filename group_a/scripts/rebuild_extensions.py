"""Rebuild the 16 pedestrian and six weather features on the published forecast origins."""
import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiment.online_counting import contains, count_asof, count_index
from experiment.run_march_validation import COLS
from traffic_preprocessing.a3_events import INDEX_PATH, locate_raw
from traffic_preprocessing.asof.common import ARMS, BIN_MS, LAGS, digest, read_json, require
from traffic_preprocessing.asof.history import CoverageIndex

PACKAGE = ROOT / "data/training/sitpet_asof_v1"
GEOMETRY = ROOT / "data/raw/sitpet/layout/movement_relation_geofences.geojson"
STATION = ROOT / "data/raw/weather/freisaal_145/freisaal_hourly_202501_06.csv"
TIME = "origin_timestamp_utc"
EVENT_FIELDS = ["arm", "event_time_ms", "confirmed_at_ms", "available_at_ms"]


def crossing_entries(tracks, polygons, rule):
    """Return one first tracking-point entry per ID and crosswalk, once the ID is confirmed."""
    identifiers = tracks.object_id.to_numpy(np.int64)
    times = tracks.timestamp_ms.to_numpy(np.int64)
    starts_track = np.r_[True, identifiers[1:] != identifiers[:-1]]
    require((np.diff(identifiers) >= 0).all() and
            (np.diff(times)[~starts_track[1:]] > 0).all(), "Unordered track observations")
    first_rows = np.flatnonzero(starts_track)
    row = np.arange(len(tracks))
    tracking = tracks.tracking_status.eq("TRACKING").to_numpy()
    pedestrian = tracking & tracks.object_class.eq("pedestrian").to_numpy()
    reset = (starts_track | ~pedestrian | ~np.r_[False, pedestrian[:-1]]
             | (np.r_[0, np.diff(times)] > rule["max_confirmation_gap_ms"]))
    run_start = np.maximum.accumulate(np.where(reset, row, 0))
    stable = pedestrian & (row - run_start + 1 >= rule["consecutive_tracking_pedestrian_points"])
    never = np.iinfo(np.int64).max
    class_time = np.minimum.reduceat(np.where(stable, times, never), first_rows)
    x, y = tracks.lon_deg.to_numpy(), tracks.lat_deg.to_numpy()
    records = []
    for arm, polygon in polygons.items():
        inside = tracking & contains(x, y, polygon)
        entry = np.minimum.reduceat(np.where(inside, times, never), first_rows)
        use = (entry != never) & (class_time != never)
        confirmed = np.maximum(entry[use], class_time[use])
        records.append(pd.DataFrame({"arm": arm, "event_time_ms": entry[use],
                                     "confirmed_at_ms": confirmed,
                                     "available_at_ms": confirmed + rule["assumed_delay_ms"]}))
    return pd.concat(records, ignore_index=True)


def scan_day(path, polygons, rule):
    events, cycles = [], []
    carry = None
    for chunk in pd.read_csv(path, usecols=COLS, chunksize=300_000):
        if chunk.empty:
            continue
        cycles.append(np.unique(chunk.timestamp_ms.to_numpy(np.int64)))
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        ids = chunk.object_id.to_numpy()
        last = np.searchsorted(ids, ids[-1])
        if last:
            events.append(crossing_entries(chunk.iloc[:last], polygons, rule))
        carry = chunk.iloc[last:].copy()
    if carry is not None:
        events.append(crossing_entries(carry, polygons, rule))
    found = pd.concat(events, ignore_index=True) if events else pd.DataFrame(columns=EVENT_FIELDS)
    return found, np.unique(np.concatenate(cycles)) if cycles else np.array([], dtype=np.int64)


def history_at_origins(origins, lookup, cycle_files, rule, columns):
    rows = []
    for _, day in origins.to_series().groupby(origins.normalize()):
        milliseconds = pd.DatetimeIndex(day).as_unit("ms").asi8
        gap = rule["max_coverage_gap_ms"]
        start = milliseconds[0] - max(LAGS) * 60_000 - gap
        relevant = [np.load(path) for first, last, path in cycle_files
                    if first <= milliseconds[-1] and last >= start]
        coverage = CoverageIndex(np.concatenate(relevant) if relevant else [],
                                 rule["assumed_delay_ms"], gap)
        for origin in milliseconds:
            values = []
            for lag in LAGS:
                bucket = origin - lag * 60_000
                covered = coverage.query(bucket, bucket + BIN_MS, origin)[0]
                values.extend(count_asof(lookup, bucket, arm, origin) if covered else pd.NA
                              for arm in ARMS)
            rows.append(values)
    return pd.DataFrame(rows, index=origins, columns=columns, dtype="Int64")


def rebuild(directories, output, dates):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    people = read_json(PACKAGE / "pedestrian_asof_summary.json")
    rule = people["rule"]
    weather = read_json(PACKAGE / "weather_asof_summary.json")
    origins = {}
    splits = read_json(ROOT / "experiment/configs/data_timing_solution.json")["splits"]
    for split, (first, end) in splits.items():
        if dates and not any(first[:10] <= day < end[:10] for day in dates):
            continue
        primary = PACKAGE / f"X_{split}_unscaled.csv.gz"
        times = pd.DatetimeIndex(pd.read_csv(primary, usecols=[TIME], parse_dates=[TIME])[TIME])
        if dates:
            times = times[times.strftime("%Y-%m-%d").isin(dates)]
        if len(times):
            origins[split] = times
    requested = sorted(set().union(*(set(ts.strftime("%Y-%m-%d")) for ts in origins.values())))
    require(not dates or set(requested) == set(dates), "Requested date has no published origin")
    index = read_json(INDEX_PATH)
    if dates:
        # Include the preceding day when a selected one-hour history crosses UTC midnight.
        days = set(requested)
        for ts in origins.values():
            days.update((ts - pd.Timedelta(hours=1, seconds=1)).strftime("%Y-%m-%d"))
        index = [entry for entry in index if entry["date_utc"] in days]
    sources = [(entry, locate_raw(entry, directories)) for entry in index]
    polygons = {f["properties"]["name"][6:]: np.asarray(f["geometry"]["coordinates"][0])
                for f in read_json(GEOMETRY)["features"] if f["properties"]["name"].startswith("zebra_")}
    require(set(polygons) == set(ARMS), "Four crosswalks required")
    station = pd.read_csv(STATION, parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
    require(station.index.is_unique, "Duplicate hourly station observation")
    station = station.loc[:, weather["feature_order"]]
    delay = pd.Timedelta(minutes=weather["publication_delay_minutes_assumed"])
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        cache = Path(temp)
        tables, cycle_files = [], []
        for entry, path in sources:
            require(digest(path) == entry["sha256"], f"Source checksum differs: {path.name}")
            table, cycles = scan_day(path, polygons, rule)
            if len(table):
                tables.append(table)
            if len(cycles):
                saved = cache / (entry["date_utc"] + ".npy")
                np.save(saved, cycles)
                cycle_files.append((cycles[0], cycles[-1], saved))
            print(f'{entry["date_utc"]}: {len(table):,} confirmed crosswalk entries', flush=True)
        lookup = count_index(pd.concat(tables, ignore_index=True)) if tables else {}
        product = cache / "extensions"
        product.mkdir()
        for split, times in origins.items():
            pedestrians = history_at_origins(times, lookup, cycle_files, rule, people["feature_columns"])
            observations = station.reindex((times - delay).floor("h")).set_axis(times)
            for kind, frame in (("pedestrian", pedestrians), ("weather", observations)):
                frame.to_csv(product / f"X_{split}_{kind}.csv.gz",
                             compression={"method": "gzip", "mtime": 0})
        product.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--date", action="append", help="Only reconstruct published origins on this UTC date")
    args = parser.parse_args()
    rebuild(args.raw_dir, args.output.resolve(), args.date)
