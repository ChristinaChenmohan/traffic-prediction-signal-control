"""Match the four preceding quarter-hours to the six confirmed vehicle signals."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WEEK_SIGNALS = HERE.parent / 'sitpet_week_validation' / 'signals'
sys.path.insert(0, str(WEEK_SIGNALS))
from audit_signals import STEP, STATES, bin_partitions, partition, self_check
from download_signals import MD5

GROUPS = {
    'east_right': '30:63:3', 'west_right': '30:63:1',
    'south_left': '30:63:4', 'south_straight': '30:63:5',
    'north_left': '30:63:7', 'north_straight': '30:63:8',
}
ARMS = ('east', 'west', 'south', 'north')
STATE_COLUMNS = [s.replace('-', '') + '_s' for s in STATES]
KNOWN = len(STATES) - 2
DAY_MS = 86_400_000


def read_signals():
    archive = WEEK_SIGNALS / 'verified_signals.zip'
    assert hashlib.md5(archive.read_bytes()).hexdigest() == MD5
    with ZipFile(archive) as bundle, bundle.open('signal_states.csv.gz') as source:
        selected = [chunk[chunk.signal_group_id.isin(GROUPS.values())]
                    for chunk in pd.read_csv(source, compression='gzip', chunksize=500_000)]
    logs = pd.concat(selected, ignore_index=True)
    logs.signal_state = logs.signal_state.fillna('unknown').str.lower().replace({'redyellow': 'red-yellow'})
    assert set(logs.signal_state).issubset(STATES[:-1])
    starts, ends = logs.start_timestamp_ms, logs.end_timestamp_ms
    assert starts.notna().all() and ends.notna().all() and (ends > starts).all()
    return logs


def signal_grid(grid, logs):
    edges = grid.start_ms.to_numpy(dtype=np.int64)
    begin, end = int(edges[0]), int(edges[-1] + STEP)
    reference = WEEK_SIGNALS / 'signal_15min.csv'
    if not reference.is_file():
        reference = WEEK_SIGNALS / 'reference_signal_15min.csv.gz'
    original_week = pd.read_csv(reference, parse_dates=['interval_start_utc'])
    wave = {}
    raw_known = np.ones(len(grid), dtype=bool)
    covered = np.ones(len(grid), dtype=bool)
    outage = np.zeros(len(grid), dtype=bool)
    long_records = []
    for movement, group in GROUPS.items():
        selected = logs.loc[logs.signal_group_id.eq(group), ['start_timestamp_ms', 'end_timestamp_ms', 'signal_state']]
        rows = [(int(a), int(b), state) for a, b, state in selected.itertuples(index=False, name=None)]
        assert rows, group
        binned, _, _ = bin_partitions(partition(rows, begin, end), begin, end)
        week = original_week[original_week.signal_group_id.eq(group)]
        positions = grid.index.get_indexer(week.interval_start_utc)
        assert len(positions) == 672 and (positions >= 0).all()
        np.testing.assert_array_equal(binned[positions], np.rint(week[STATE_COLUMNS].to_numpy()*1000).astype(np.int64))
        raw_known &= binned[:, :KNOWN].sum(axis=1) == STEP
        for a, b, state in rows:
            if b-a < DAY_MS or state not in STATES[:KNOWN]:
                continue
            # The publication infers the interval end from the next change. A known
            # state bridging the documented outage is marked unobserved in full.
            duration = np.maximum(0, np.minimum(edges + STEP, b) - np.maximum(edges, a))
            state_index = STATES.index(state)
            assert (binned[:, state_index] >= duration).all()
            binned[:, state_index] -= duration
            binned[:, STATES.index('missing')] += duration
            outage |= duration > 0
            long_records.append({'group': group, 'source_state': state,
                                 'start_utc': pd.to_datetime(a, unit='ms', utc=True).isoformat(),
                                 'end_utc': pd.to_datetime(b, unit='ms', utc=True).isoformat()})
        assert np.all(binned.sum(axis=1) == STEP)
        covered &= binned[:, :KNOWN].sum(axis=1) == STEP
        wave.update({f'{movement}_{col}': binned[:, i]/1000 for i, col in enumerate(STATE_COLUMNS)})
        print('Verified and aggregated', group, flush=True)
    wave['signal_complete'] = covered
    wave['signal_outage_overlap'] = outage
    return pd.DataFrame(wave, index=grid.index), raw_known, long_records


def main():
    self_check()
    grid = pd.read_csv(HERE / 'traffic_weather_15min.csv', parse_dates=['origin_timestamp_utc'])
    grid = grid.set_index('origin_timestamp_utc', verify_integrity=True)
    assert grid.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    candidates = grid.usable_training_window
    assert len(grid) == 17376 and int(candidates.sum()) == 10722
    signals, raw_known, long_records = signal_grid(grid, read_signals())

    count_columns = [f'{arm}_target_first_touch' for arm in ARMS]
    origins = ['origin_timestamp_local', 'local_hour', 'local_weekday', 'is_weekend', 'is_public_holiday',
               'station_id', 'weather_obs_timestamp_utc', 'weather_available_at_utc_assumed',
               'weather_age_minutes', 'weather_match', 'tl', 'rf', 'rr', 'ff', 'dd', 'p']
    target = grid.loc[candidates, origins + count_columns].copy()
    target[count_columns] = target[count_columns].astype('int64')
    prior = pd.concat([grid[count_columns].rename(columns={col: col.replace('_target', '') for col in count_columns}),
                       signals], axis=1)
    prior = prior.assign(start_utc=prior.index)
    lags = [prior.shift(n).loc[candidates].add_prefix(f'past_{15*n}m_') for n in (4, 3, 2, 1)]
    windows = pd.concat([target, *lags], axis=1)
    for n in (4, 3, 2, 1):
        prefix = f'past_{15*n}m_'
        assert (windows[prefix + 'start_utc'] == windows.index - pd.Timedelta(minutes=15*n)).all()
        cols = [prefix + f'{arm}_first_touch' for arm in ARMS]
        windows[cols] = windows[cols].astype('int64')
    complete = windows[[f'past_{m}m_signal_complete' for m in (60, 45, 30, 15)]].all(axis=1)
    # Independent check against the full grid before selecting candidate windows.
    expected = signals.signal_complete.rolling(4).sum().shift(1).eq(4).loc[candidates]
    assert complete.equals(expected) and windows.weather_match.all()
    windows['usable_window_with_signals'] = complete
    outage = windows[[f'past_{m}m_signal_outage_overlap' for m in (60, 45, 30, 15)]].any(axis=1)
    assert not (complete & outage).any()
    raw_complete = pd.Series(raw_known, index=grid.index).rolling(4).sum().shift(1).eq(4).loc[candidates]
    assert (raw_complete & ~complete).equals(raw_complete & outage)

    monthly = pd.DataFrame({'complete': complete}).groupby(windows.index.strftime('%Y-%m')).complete.agg(['size', 'sum'])
    summary = {
        'candidate_windows': len(windows), 'complete_windows': int(complete.sum()),
        'incomplete_windows': int((~complete).sum()), 'complete_fraction': float(complete.mean()),
        'complete_before_outage_screen': int(raw_complete.sum()),
        'windows_lost_to_outage_screen': int((raw_complete & outage).sum()),
        'window_rule': 'All four preceding 15-min intervals have 900 seconds of known state for each of six signals.',
        'completeness_scope': 'Coverage of archived states; signal switching time accuracy and real-time availability are not established.',
        'confirmed_signal_groups': GROUPS, 'source_signal_archive_md5': MD5,
        'long_known_records_reclassified_as_missing': long_records,
        'monthly_by_target_utc_month': {
            month: {'candidate_windows': int(row['size']), 'complete_windows': int(row['sum'])}
            for month, row in monthly.iterrows()},
        'verification': 'Full quarter-hour state durations sum to 900 seconds; all six match the prior 672-bin audit; all historical timestamp offsets and completeness flags checked.',
    }
    signals.to_csv(HERE / 'signal_states_15min.csv', index_label='interval_start_utc')
    windows.to_csv(HERE / 'training_windows_with_history_signals.csv')
    (HERE / 'historical_signal_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
