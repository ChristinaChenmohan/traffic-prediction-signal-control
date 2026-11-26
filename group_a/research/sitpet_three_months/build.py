"""Build and validate SIT-PET's three-month or full public traffic/weather grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent / 'sitpet_week_validation'
FULL = HERE.parent / 'sitpet_full_public'
sys.path.insert(0, str(WEEK / 'traffic'))
import audit_traffic as traffic

START = pd.Timestamp('2025-04-01', tz='UTC')
END = pd.Timestamp('2025-07-01', tz='UTC')
FIRST_PUBLIC_DAY = pd.Timestamp('2025-01-01', tz='UTC')
WEATHER = HERE.parents[2] / 'data/raw/weather/freisaal_145/freisaal_hourly_202501_06.csv'
FIELDS = ['tl', 'rf', 'rr', 'ff', 'dd', 'p']
# EDM list 6487, Austrian public holidays, including its Easter and Pentecost Sundays.
HOLIDAYS = {'2025-01-01', '2025-01-06', '2025-04-20', '2025-04-21', '2025-05-01', '2025-05-29',
            '2025-06-08', '2025-06-09', '2025-06-19'}


def dates(start, end):
    first = max(FIRST_PUBLIC_DAY, start - pd.Timedelta(days=1))
    return pd.date_range(first, end - pd.Timedelta(days=1)).strftime('%Y-%m-%d')


def cached_day(day):
    for cache in (WEEK / 'traffic/daily', HERE / 'daily', FULL / 'daily'):
        outputs = [cache / (day + suffix) for suffix in ('.json', '.csv.gz', '_cycles.npy')]
        if all(path.is_file() for path in outputs):
            return cache


def process(path):
    traffic.CACHE = path.parent.parent / 'daily'
    traffic.process(path)


def process_ready(watch, start, end):
    remaining = {day for day in dates(start, end) if cached_day(day) is None}
    running = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        while remaining or running:
            for day in sorted(remaining):
                for root in (HERE, FULL):
                    path = root / 'raw' / f'tracks_{day}.csv.gz'
                    if path.is_file() and path.with_suffix('.manifest.json').is_file():
                        running[day] = pool.submit(process, path)
                        break
            remaining.difference_update(running)
            for day in list(running):
                if running[day].done():
                    running.pop(day).result()
                    print('PARSED', day, flush=True)
            if not watch and not running:
                break
            if remaining or running:
                time.sleep(5)


def weather_grid(flow):
    source = pd.read_csv(WEATHER, parse_dates=['timestamp_utc'])
    source = source.rename(columns={'timestamp_utc': 'weather_obs_timestamp_utc'})
    obs = source.weather_obs_timestamp_utc
    assert obs.is_monotonic_increasing and obs.is_unique and obs.dt.minute.eq(0).all()
    buffer = pd.Timedelta(hours=1)
    source['weather_available_at_utc_assumed'] = obs + buffer
    merged = pd.merge_asof(flow, source, left_on='origin_timestamp_utc',
                           right_on='weather_available_at_utc_assumed', direction='backward')
    age = (merged.origin_timestamp_utc - merged.weather_obs_timestamp_utc).dt.total_seconds() / 60
    matched = age.ge(60) & age.lt(120) & merged[FIELDS].notna().all(axis=1)
    weather_columns = FIELDS + [field + '_flag' for field in FIELDS]
    merged.loc[~matched, weather_columns] = np.nan
    merged['weather_age_minutes'] = age.where(matched).astype('Int64')
    for col in ('weather_obs_timestamp_utc', 'weather_available_at_utc_assumed'):
        merged[col] = merged[col].where(matched)
    merged['weather_match'] = matched
    merged['station_id'] = 145
    merged['weather_publication_buffer_minutes_assumed'] = 60
    merged['rr_interval_start_exclusive_utc'] = merged.weather_obs_timestamp_utc - buffer
    merged['rr_interval_end_inclusive_utc'] = merged.weather_obs_timestamp_utc
    local = merged.origin_timestamp_utc.dt.tz_convert('Europe/Vienna')
    merged['origin_timestamp_local'] = local
    merged['local_date'] = local.dt.strftime('%Y-%m-%d')
    merged['local_hour'] = local.dt.hour
    merged['local_weekday'] = local.dt.dayofweek
    merged['is_weekend'] = local.dt.dayofweek.ge(5)
    merged['is_public_holiday'] = merged.local_date.isin(HOLIDAYS)
    return merged


def build(start, end):
    partitions = {day: cached_day(day) for day in dates(start, end)}
    missing = [day for day, cache in partitions.items() if cache is None]
    if missing:
        raise SystemExit('Missing processed partitions: ' + ', '.join(missing))
    start_ms, end_ms = start.value // 1_000_000, end.value // 1_000_000
    cycles = np.concatenate([np.load(cache / f'{day}_cycles.npy') for day, cache in partitions.items()])
    coverage, _ = traffic.observed_coverage(cycles, start_ms, end_ms, output=None, widths=(traffic.BIN,))
    del cycles
    flow = coverage[0].rename(columns={'start_utc': 'origin_timestamp_utc'})

    arms = traffic.ARMS
    entries = [f'{arm}_in_first_ms' for arm in arms]
    cols = ['object_id', 'class_vehicle', 'tracking_points', 'raw_last_ms', *entries]
    summaries = pd.concat([pd.read_csv(cache / f'{day}.csv.gz', usecols=cols, index_col='object_id')
                           for day, cache in partitions.items()])
    duplicates = summaries.index.duplicated(keep=False)
    if duplicates.any():
        summaries = pd.concat([summaries.loc[~duplicates], traffic.merge_stats([summaries.loc[duplicates]])])
    # Vehicle is the majority class exactly when its TRACKING points exceed half.
    vehicles = summaries.loc[summaries.class_vehicle.gt(summaries.tracking_points / 2), entries + ['raw_last_ms']]
    del summaries
    in_ms = vehicles[entries].min(axis=1)
    vehicles = vehicles.loc[in_ms.ge(start_ms) & in_ms.lt(end_ms)]
    first_arm = vehicles[entries].fillna(np.inf).to_numpy().argmin(axis=1)
    bins = ((in_ms.loc[vehicles.index] - start_ms) // traffic.BIN).astype(int)
    last_end = vehicles.raw_last_ms.groupby(bins).max().reindex(flow.index)
    counts = np.bincount(bins.to_numpy() * len(arms) + first_arm,
                         minlength=len(flow) * len(arms)).reshape(len(flow), len(arms))

    flow['valid_target'] = flow.coverage_status.eq('observed_no_gap_gt1s')
    for index, arm in enumerate(arms):
        flow[f'{arm}_first_touch'] = counts[:, index]
        flow[f'{arm}_target_first_touch'] = flow[f'{arm}_first_touch'].where(flow.valid_target).astype('Int64')
    flow['all_first_touch'] = counts.sum(axis=1)
    flow['last_counted_track_end_ms'] = last_end.astype('Int64')
    flow = weather_grid(flow)
    flow['usable_training_window'] = flow.valid_target.rolling(5).sum().eq(5) & flow.weather_match
    return flow


def check_week():
    start = pd.Timestamp('2025-05-26', tz='UTC')
    end = pd.Timestamp('2025-06-02', tz='UTC')
    actual = build(start, end)
    original = pd.read_csv(WEEK / 'week_traffic_signal_weather_15min.csv')
    cols = ['observed_cycles', 'first_cycle_ms', 'last_cycle_ms', 'gap_span_ms_gt_1s', 'gap_span_ms_gt_10s', 'gap_span_ms_gt_60s',
            'edge_censored_span_ms', 'coverage_status', 'valid_target', 'all_first_touch', *FIELDS,
            'weather_age_minutes', 'is_public_holiday']
    cols += [field + '_flag' for field in FIELDS]
    cols += [f'{arm}_{metric}' for arm in traffic.ARMS for metric in ('first_touch', 'target_first_touch')]
    pd.testing.assert_frame_equal(actual[cols], original[cols], check_dtype=False)
    assert actual.weather_obs_timestamp_utc.eq(pd.to_datetime(original.weather_obs_timestamp_utc, utc=True)).all()
    assert int(actual.valid_target.sum()) == 473
    assert int(actual.usable_training_window.sum()) == 423
    start_ms, end_ms = START.value // 1_000_000, END.value // 1_000_000
    boundary_cycles = np.array([start_ms, end_ms - 1, end_ms], dtype=np.int64)
    grids, _ = traffic.observed_coverage(boundary_cycles, start_ms, end_ms, output=None, widths=(traffic.BIN,))
    assert grids[0].start_ms.is_monotonic_increasing and grids[0].end_ms.iloc[-1] == end_ms
    print('Week parity verified: all 672 rows; 473 valid target bins, 423 training windows', flush=True)
    print('Three-month timestamp grid verified across the Windows 32-bit integer boundary', flush=True)


def verify(flow, start, end):
    origins = pd.date_range(start, end, freq='15min')[:-1]
    assert pd.DatetimeIndex(flow.origin_timestamp_utc).equals(origins)
    assert flow[[arm + '_first_touch' for arm in traffic.ARMS]].sum(axis=1).eq(flow.all_first_touch).all()
    targets = flow[[arm + '_target_first_touch' for arm in traffic.ARMS]]
    assert targets.notna().all(axis=1).eq(flow.valid_target).all()
    assert targets.isna().all(axis=1).eq(~flow.valid_target).all()
    matched = flow.loc[flow.weather_match]
    assert matched.weather_available_at_utc_assumed.le(matched.origin_timestamp_utc).all()
    assert matched.weather_age_minutes.between(60, 119).all()
    assert matched[FIELDS].notna().all().all()
    assert flow.loc[~flow.weather_match, FIELDS].isna().all().all()
    # Verify every flag independently from the rolling calculation.
    run = 0
    for valid, weather, usable in flow[['valid_target', 'weather_match', 'usable_training_window']].itertuples(index=False, name=None):
        run = run + 1 if valid else 0
        assert usable == (run >= 5 and weather)


def write_results(flow, start, end, output):
    verify(flow, start, end)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'traffic_weather_15min.csv'
    flow.to_csv(path, index=False)
    monthly = flow.groupby(flow.origin_timestamp_utc.dt.strftime('%Y-%m'))[
        ['valid_target', 'weather_match', 'usable_training_window']].agg(['size', 'sum'])
    sensitivity = {}
    for gap in (1, 10, 60):
        valid = flow.observed_cycles.gt(0) & flow[f'gap_span_ms_gt_{gap}s'].eq(0) & flow.edge_censored_span_ms.eq(0)
        sensitivity[str(gap)] = {'target_bins': int(valid.sum()),
                                 'windows': int((valid.rolling(5).sum().eq(5) & flow.weather_match).sum())}
    totals = {arm: int(flow[f'{arm}_first_touch'].sum()) for arm in traffic.ARMS}
    summary = {'utc_start_inclusive': start.isoformat(), 'utc_end_exclusive': end.isoformat(),
               'duration_days': (end - start).days, 'raw_daily_partitions': len(dates(start, end)),
               'quarter_hour_bins': len(flow), 'traffic_valid_target_bins': int(flow.valid_target.sum()),
               'weather_matched_bins': int(flow.weather_match.sum()),
               'usable_training_windows': int(flow.usable_training_window.sum()),
               'first_touch_counts': totals, 'counts_by_gap_threshold_seconds': sensitivity,
               'monthly_by_target_utc_month': {
                   month: {'quarter_hour_bins': int(row[('valid_target', 'size')]),
                           'traffic_valid_target_bins': int(row[('valid_target', 'sum')]),
                           'weather_matched_bins': int(row[('weather_match', 'sum')]),
                           'usable_training_windows': int(row[('usable_training_window', 'sum')])}
                   for month, row in monthly.iterrows()},
               'traffic_window_rule': 'Past 4 and target 15-minute bins pass strict coverage; weather matched at prediction origin.',
               'signal_filter_applied': False,
               'trajectory_completion_caveat': 'Full-track classification is retrospective; time coverage does not prove real-time feature availability.',
               'weather_buffer_minutes_assumed': 60,
               'verification': 'Passed: exact continuous UTC grid, four-arm count balance, missing target masks, weather availability and all window flags.'}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true', help='Wait for downloader while parsing completed files')
    parser.add_argument('--check-week', action='store_true', help='Check the extended algorithm against the known week')
    parser.add_argument('--full', action='store_true', help='Process all six public months, January–June 2025')
    args = parser.parse_args()
    if args.check_week:
        check_week()
    else:
        start = FIRST_PUBLIC_DAY if args.full else START
        process_ready(args.watch, start, END)
        write_results(build(start, END), start, END, FULL if args.full else HERE)
