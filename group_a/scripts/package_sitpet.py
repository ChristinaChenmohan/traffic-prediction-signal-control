"""Package and verify the versioned SIT-PET v1.1 derived tables."""

import argparse
import csv
from datetime import date, datetime, timedelta
import gzip
import hashlib
import io
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'data/processed/sitpet_v1_1'
WEATHER = ROOT / 'data/raw/weather/freisaal_145/freisaal_hourly_202501_06.csv'
LAYOUT = ROOT / 'data/raw/sitpet/layout/movement_relation_geofences.geojson'
TABLES = {
    'traffic_weather_15min.csv': (17376, 'usable_training_window', 10722),
    'signal_states_15min.csv': (17376, None, None),
    'pedestrian_crosswalks_15min.csv': (17376, None, None),
    'training_windows_with_history_signals.csv': (10722, 'usable_window_with_signals', 9623),
    'training_windows_with_pedestrians.csv': (9623, 'usable_window_with_pedestrians', 9623),
}
REPORTS = ('summary.json', 'historical_signal_summary.json', 'pedestrian_window_summary.json')
RECORD = 19231310
START = date(2025, 1, 1)
END = date(2025, 7, 1)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_bytes((json.dumps(value, sort_keys=True, indent=2) + '\n').encode('utf-8'))


def table_shape(data, flag):
    rows = csv.reader(io.StringIO(data.decode('utf-8')))
    header = next(rows)
    assert len(set(header)) == len(header), 'Duplicate CSV columns'
    flag_column = header.index(flag) if flag else None
    total = valid = 0
    for row in rows:
        assert len(row) == len(header), 'CSV row width mismatch'
        total += 1
        if flag_column is not None:
            assert row[flag_column] in ('True', 'False'), flag
            valid += row[flag_column] == 'True'
    return total, len(header), valid


def track_sources(source):
    roots = [source.parent / 'sitpet_week_validation', source.parent / 'sitpet_three_months', source]
    records = []
    for i in range((END - START).days):
        day = (START + timedelta(days=i)).isoformat()
        name = f'tracks_{day}.csv.gz'
        raw = next((root / 'raw' / name for root in roots if (root / 'raw' / name).is_file()), None)
        if raw is None:
            raise FileNotFoundError(name)
        manifest = json.loads(raw.with_suffix('.manifest.json').read_text(encoding='utf-8'))
        assert manifest['fixed_record'] == RECORD and manifest['zip_member']['name'] == name
        assert raw.stat().st_size == manifest['zip_member']['size']
        records.append({'date_utc': day, 'name': name, 'archive': manifest['source_archive'],
                        'source_url': manifest['source_url'], 'size_bytes': raw.stat().st_size,
                        'sha256': manifest['sha256']})
    return records


def export(source):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, (expected_rows, flag, expected_valid) in TABLES.items():
        data = (source / name).read_bytes().replace(b'\r\n', b'\n')
        rows, columns, valid = table_shape(data, flag)
        assert rows == expected_rows and (flag is None or valid == expected_valid), name
        target = OUTPUT / (name + '.gz')
        with target.open('wb') as file, gzip.GzipFile(filename='', mode='wb', fileobj=file, mtime=0) as zipped:
            zipped.write(data)
        files[target.name] = {'rows': rows, 'columns': columns, 'csv_sha256': sha256(data)}
    for name in REPORTS:
        (OUTPUT / name).write_bytes((source / name).read_bytes().replace(b'\r\n', b'\n'))
        files[name] = {}
    sources = track_sources(source)
    write_json(OUTPUT / 'raw_tracks_index.json', sources)
    files['raw_tracks_index.json'] = {'daily_files': len(sources), 'source_bytes': sum(r['size_bytes'] for r in sources)}
    for name, metadata in files.items():
        data = (OUTPUT / name).read_bytes()
        metadata.update({'size_bytes': len(data), 'sha256': sha256(data)})
    signals = json.loads((OUTPUT / 'historical_signal_summary.json').read_text(encoding='utf-8'))
    write_json(OUTPUT / 'dataset_manifest.json', {
        'dataset': 'SIT-PET v1.1 January–June 2025 derived data', 'schema_version': 1,
        'start_utc_inclusive': START.isoformat(), 'end_utc_exclusive': END.isoformat(),
        'records': {'sitpet': f'https://zenodo.org/records/{RECORD}',
                    'weather': 'https://doi.org/10.60669/9bdm-yq93', 'weather_station_id': 145,
                    'weather_hourly_csv_sha256': sha256(WEATHER.read_bytes()),
                    'geofence_sha256': sha256(LAYOUT.read_bytes()),
                    'signals_zip_md5': signals['source_signal_archive_md5']},
        'source_license': 'CC-BY-4.0', 'files': files,
    })


def verify():
    manifest = json.loads((OUTPUT / 'dataset_manifest.json').read_text(encoding='utf-8'))
    assert sha256(WEATHER.read_bytes()) == manifest['records']['weather_hourly_csv_sha256']
    assert sha256(LAYOUT.read_bytes()) == manifest['records']['geofence_sha256']
    expected_names = {name + '.gz' for name in TABLES} | set(REPORTS) | {'raw_tracks_index.json'}
    assert set(manifest['files']) == expected_names
    for name, metadata in manifest['files'].items():
        data = (OUTPUT / name).read_bytes()
        assert len(data) == metadata['size_bytes'] and sha256(data) == metadata['sha256'], name
        if name.endswith('.csv.gz'):
            expected_rows, flag, expected_valid = TABLES[name.removesuffix('.gz')]
            csv_bytes = gzip.decompress(data)
            assert sha256(csv_bytes) == metadata['csv_sha256'], name
            rows, columns, valid = table_shape(csv_bytes, flag)
            assert rows == expected_rows == metadata['rows'] and columns == metadata['columns'], name
            assert flag is None or valid == expected_valid, name
            print(f'{name}: {rows:,} rows, {len(data):,} bytes')
    tracks = json.loads((OUTPUT / 'raw_tracks_index.json').read_text(encoding='utf-8'))
    days = [(START + timedelta(days=i)).isoformat() for i in range((END - START).days)]
    assert [entry['date_utc'] for entry in tracks] == days
    print('Verified dataset files, window counts and 181 source dates.')


def verify_extensions():
    """Check aligned pedestrian counts and reconstruct published weather from station observations."""
    package = ROOT / 'data/training/sitpet_asof_v1'
    pedestrian = json.loads((package / 'pedestrian_asof_summary.json').read_text(encoding='utf8'))
    weather = json.loads((package / 'weather_asof_summary.json').read_text(encoding='utf8'))
    time_column = 'origin_timestamp_utc'
    fields = weather['feature_order']
    delay = timedelta(minutes=weather['publication_delay_minutes_assumed'])
    with WEATHER.open(encoding='utf-8-sig', newline='') as stream:
        station = {datetime.fromisoformat(r['timestamp_utc']): r for r in csv.DictReader(stream)}

    windows = 0
    for split in ('train', 'validation', 'test'):
        weather_file = package / f'X_{split}_weather.csv.gz'
        ped_file = package / f'X_{split}_pedestrian.csv.gz'
        expected = weather['splits'][split]
        if sha256(weather_file.read_bytes()) != expected['output_sha256']:
            raise ValueError(f'Weather release hash differs for {split}')
        if sha256(ped_file.read_bytes()) != expected['input_sha256'][ped_file.name]:
            raise ValueError(f'Pedestrian release hash differs for {split}')
        with gzip.open(package / f'y_{split}.csv.gz', 'rt', newline='') as labels, \
             gzip.open(ped_file, 'rt', newline='') as people, \
             gzip.open(weather_file, 'rt', newline='') as observations:
            people_rows = csv.DictReader(people)
            weather_rows = csv.DictReader(observations)
            if (people_rows.fieldnames != [time_column, *pedestrian['feature_columns']]
                    or weather_rows.fieldnames != [time_column, *fields]):
                raise ValueError(f'Extension schema differs for {split}')
            count = 0
            for label, ped, obs in zip(csv.DictReader(labels), people_rows, weather_rows, strict=True):
                origin = label[time_column]
                if origin != ped[time_column] or origin != obs[time_column]:
                    raise ValueError(f'Misaligned extension at {split} {origin}')
                available_hour = (datetime.fromisoformat(origin) - delay).replace(minute=0)
                if any(float(obs[k]) != float(station[available_hour][k]) for k in fields):
                    raise ValueError(f'Weather values differ from station observations at {origin}')
                if any(int(ped[k]) < 0 for k in pedestrian['feature_columns']):
                    raise ValueError(f'Negative pedestrian count at {origin}')
                count += 1
            if count != expected['windows'] or count != pedestrian['splits'][split]['usable_windows']:
                raise ValueError(f'Extension row count differs for {split}')
            windows += count
    print(f'Verified 16 pedestrian columns and reconstructed six weather values at {windows:,} origins.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'group_a/research/sitpet_full_public')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--extensions', action='store_true', help='Also verify the published aligned features')
    args = parser.parse_args()
    if not args.verify:
        export(args.source.resolve())
    verify()
    if args.extensions:
        verify_extensions()
