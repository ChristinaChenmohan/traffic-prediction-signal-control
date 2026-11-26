"""Count observed pedestrian track entries at four zebras and join historical lags."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sitpet_three_months'))
from build import END, FIRST_PUBLIC_DAY, WEEK, cached_day, dates, traffic

LAYOUT = traffic.LAYOUT / 'movement_relation_geofences.geojson'
ZEBRAS = {item['properties']['name'].removeprefix('zebra_'): np.array(item['geometry']['coordinates'][0])
          for item in traffic.FEATURES if item['properties']['name'].startswith('zebra_')}
COUNT_COLUMNS = [f'{arm}_pedestrian_crosswalk_entries' for arm in ZEBRAS]
TRACK_COLUMNS = ['object_id', 'timestamp_ms', 'lon_deg', 'lat_deg', 'tracking_status']
LAGS = (60, 45, 30, 15)
BIN = traffic.BIN


def track_catalog(day):
    cache = cached_day(day)
    assert cache is not None, day
    meta = json.loads((cache / f'{day}.json').read_text(encoding='utf-8'))
    stats = pd.read_csv(cache / f'{day}.csv.gz', usecols=['object_id', 'class_pedestrian', 'tracking_points'])
    assert len(stats) == meta['unique_ids'], day
    ids = stats.object_id.to_numpy(dtype=np.int64)
    pedestrian_ids = ids[stats.class_pedestrian.gt(stats.tracking_points / 2)]
    source = Path(meta['source'])
    if not source.is_absolute():
        # Day receipts created before the source tools moved record research/... at the root.
        if source.parts[0] == 'research':
            source = Path('group_a') / source
        source = traffic.ROOT / source
    assert source.stat().st_size == meta['signature']['size'], day
    return source, meta['raw_rows'], ids, pedestrian_ids


def count_day(path, expected_rows, pedestrian_ids):
    counts = {}
    hits = {arm: [] for arm in ZEBRAS}
    rows = 0
    for chunk in pd.read_csv(path, usecols=TRACK_COLUMNS, chunksize=1_000_000):
        rows += len(chunk)
        tracked = chunk[chunk.object_id.isin(pedestrian_ids) & chunk.tracking_status.eq('TRACKING')]
        x, y = tracked.lon_deg.to_numpy(), tracked.lat_deg.to_numpy()
        for arm, polygon in ZEBRAS.items():
            inside = traffic.contains(x, y, polygon)
            hit = tracked.loc[inside, ['object_id', 'timestamp_ms']].groupby('object_id').timestamp_ms.min()
            if not hit.empty:
                hits[arm].append(hit)
    assert rows == expected_rows, (path.name, rows, expected_rows)
    for arm, parts in hits.items():
        first = pd.concat(parts).groupby(level=0).min() if parts else pd.Series(dtype='int64')
        counts[arm] = (first.astype('int64') // BIN * BIN).value_counts().to_dict()
        assert sum(counts[arm].values()) == len(first)
    return counts, rows


def collect_counts():
    days = dates(FIRST_PUBLIC_DAY, END)
    cache = HERE / 'pedestrian_daily'
    cache.mkdir(exist_ok=True)
    output = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        catalog = list(pool.map(track_catalog, days))
        object_ids = np.concatenate([row[2] for row in catalog])
        assert len(np.unique(object_ids)) == len(object_ids), 'Track IDs must be unique across files'
        del object_ids
        print(f'Checked {len(days)} source files and track ID uniqueness', flush=True)
        jobs = {}
        layout_hash = hashlib.sha256(LAYOUT.read_bytes()).hexdigest()
        for day, (path, rows, _, ped_ids) in zip(days, catalog):
            manifest = json.loads(path.with_suffix('.manifest.json').read_text(encoding='utf-8'))
            signature = {'track_sha256': manifest['sha256'], 'layout_sha256': layout_hash, 'version': 1}
            destination = cache / f'{day}.json'
            if destination.exists():
                existing = json.loads(destination.read_text(encoding='utf-8'))
                if existing['signature'] == signature and existing['raw_rows'] == rows:
                    output.append(existing)
                    continue
            future = pool.submit(count_day, path, rows, ped_ids)
            jobs[future] = (day, destination, signature, len(ped_ids))
        del catalog
        for future in as_completed(jobs):
            day, destination, signature, ped_count = jobs[future]
            counts, rows = future.result()
            record = {'date': day, 'raw_rows': rows, 'pedestrian_track_ids': ped_count,
                      'counts_by_start_ms': counts, 'signature': signature}
            temp = destination.with_suffix('.tmp')
            temp.write_text(json.dumps(record), encoding='utf-8')
            temp.replace(destination)
            output.append(record)
            print(f'Counted {day} ({len(output)}/{len(days)})', flush=True)
    assert len(output) == len(days)
    return output


def main():
    assert set(ZEBRAS) == {'east', 'west', 'south', 'north'}
    daily = collect_counts()
    grid = pd.read_csv(HERE / 'traffic_weather_15min.csv', usecols=['start_ms', 'valid_target'])
    starts = pd.Index(grid.start_ms)
    assert len(starts) == 17376 and np.all(np.diff(starts) == BIN)
    total = {arm: {} for arm in ZEBRAS}
    for day in daily:
        for arm, counts in day['counts_by_start_ms'].items():
            for start_ms, value in counts.items():
                t = int(start_ms)
                total[arm][t] = total[arm].get(t, 0) + value
    observed = pd.DataFrame(index=starts)
    for arm, column in zip(ZEBRAS, COUNT_COLUMNS):
        observed[column] = pd.Series(total[arm], dtype='int64').reindex(starts, fill_value=0)
    observed.index = pd.to_datetime(starts, unit='ms', utc=True).rename('interval_start_utc')
    observed['pedestrian_coverage_complete'] = grid.valid_target.to_numpy()
    observed[COUNT_COLUMNS] = observed[COUNT_COLUMNS].where(observed.pedestrian_coverage_complete).astype('Int64')
    assert observed[COUNT_COLUMNS].notna().all(axis=1).equals(observed.pedestrian_coverage_complete)

    base = pd.read_csv(HERE / 'training_windows_with_history_signals.csv', parse_dates=['origin_timestamp_utc'])
    windows = base.loc[base.usable_window_with_signals].set_index('origin_timestamp_utc', verify_integrity=True)
    assert len(windows) == 9623
    history = []
    for lag in LAGS:
        prefix = f'past_{lag}m_'
        targets = pd.DatetimeIndex(pd.to_datetime(windows[prefix + 'start_utc'], utc=True))
        assert targets.equals(windows.index - pd.Timedelta(minutes=lag))
        assert targets.isin(observed.index).all()
        matched = observed.reindex(targets).set_axis(windows.index)
        history.append(matched.add_prefix(prefix))
    windows = pd.concat([windows, *history], axis=1)
    flags = [f'past_{lag}m_pedestrian_coverage_complete' for lag in LAGS]
    columns = [f'past_{lag}m_{name}' for lag in LAGS for name in COUNT_COLUMNS]
    complete = windows[flags].all(axis=1)
    assert complete.equals(windows[columns].notna().all(axis=1))
    windows['usable_window_with_pedestrians'] = complete
    used_bins = pd.DatetimeIndex(pd.to_datetime(windows[[f'past_{n}m_start_utc' for n in LAGS]].stack().unique(), utc=True))
    used = observed.loc[used_bins, COUNT_COLUMNS]
    monthly = complete.groupby(windows.index.strftime('%Y-%m')).agg(['size', 'sum'])
    summary = {
        'candidate_windows': len(windows), 'complete_windows': int(complete.sum()),
        'incomplete_windows': int((~complete).sum()), 'distinct_historical_15min_bins': len(used),
        'windows_with_at_least_one_observed_crosswalk_entry': int(windows[columns].gt(0).fillna(False).any(axis=1).sum()),
        'crosswalk_entries_in_distinct_historical_bins': {col: int(used[col].sum()) for col in COUNT_COLUMNS},
        'raw_daily_partitions_checked': len(daily), 'raw_rows_read': sum(day['raw_rows'] for day in daily),
        'monthly_by_target_utc_month': {month: {'candidate_windows': int(row['size']), 'complete_windows': int(row['sum'])}
                                        for month, row in monthly.iterrows()},
        'count_rule': 'A strict majority of TRACKING points is pedestrian; count each track once per official crosswalk at first TRACKING point inside it.',
        'coverage_rule': 'Original shared raw trajectory timestamp coverage. Valid time bins with no matching crosswalk observation contain zero.',
        'scope': 'Observed track entries; the archive is spatially filtered, and full-track classification is retrospective.',
    }
    observed.to_csv(HERE / 'pedestrian_crosswalks_15min.csv')
    windows.to_csv(HERE / 'training_windows_with_pedestrians.csv')
    (HERE / 'pedestrian_window_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
