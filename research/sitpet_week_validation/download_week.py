"""Download fixed Zenodo ZIP members; reuse the existing June 1 sample."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import shutil
import struct
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'dataset_search_round2' / 'trajectory_evidence'
RAW = ROOT / 'raw'
BASE = 'https://zenodo.org/api/records/19231310/files/'


def range_request(url, first, last):
    req = urllib.request.Request(url, headers={'Range': f'bytes={first}-{last}'})
    response = urllib.request.urlopen(req, timeout=30)
    if response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {first}-{last}/'):
        response.close()
        raise RuntimeError('Server did not return the exact requested byte range')
    return response


def fetch_piece(url, first, length, piece):
    if piece.exists() and piece.stat().st_size == length:
        return piece
    temp = piece.with_suffix('.writing')
    if temp.exists() and temp.stat().st_size > length:
        temp.unlink()
    for attempt in range(5):
        try:
            have = temp.stat().st_size if temp.exists() else 0
            while have < length:
                end = length if attempt == 0 else min(length, have + 4 * 1024 * 1024)
                with range_request(url, first + have, first + end - 1) as response, temp.open('ab') as out:
                    deadline = time.monotonic() + (180 if attempt == 0 else 90)
                    while block := response.read1(1024 * 1024):
                        out.write(block)
                        if time.monotonic() >= deadline:
                            raise TimeoutError('Range exceeded its download deadline')
                have = temp.stat().st_size
                if have != end:
                    raise OSError(f'Incomplete range: cached {have} of {end} expected bytes')
            temp.replace(piece)
            return piece
        except Exception as exc:
            if attempt == 4:
                raise
            print(f'piece retry {piece.name}: {exc}', flush=True)
            time.sleep(2)


def download(archive, entry, chunk_bytes=2 * 1024 * 1024, piece_workers=10):
    target = RAW / entry['name']
    partial = target.with_suffix(target.suffix + '.partial')
    url = BASE + archive + '/content'
    assert entry['method'] == 0 and entry['size'] == entry['compressed']
    if not target.exists() and entry['name'] == 'tracks_2025-06-01.csv.gz' and (OLD / entry['name']).is_file():
        shutil.copyfile(OLD / entry['name'], partial)
        assert partial.stat().st_size == entry['size']
        partial.replace(target)
    if not target.exists():
        for attempt in range(4):
            try:
                with range_request(url, entry['offset'], entry['offset'] + 29) as response:
                    header = response.read()
                assert header[:4] == b'PK\x03\x04'
                local = struct.unpack('<4s5H3L2H', header)
                first = entry['offset'] + 30 + local[-2] + local[-1]
                have = partial.stat().st_size if partial.exists() else 0
                assert have <= entry['size']
                pieces = RAW / (entry['name'] + '.pieces')
                pieces.mkdir(exist_ok=True)
                # Preserve completed pieces if a resumed run changes chunk size.
                cached = {int(p.stem): p.stat().st_size for p in pieces.glob('*.bin')
                          if int(p.stem) >= have}
                jobs = []
                offset = have
                for stop in [*sorted(cached), entry['size']]:
                    while offset < stop:
                        length = min(chunk_bytes, stop - offset)
                        jobs.append((offset, length))
                        offset += length
                    if stop in cached:
                        jobs.append((stop, cached[stop]))
                        offset += cached[stop]
                # One day at a time makes finished days available to the parser.
                # Persist out-of-order pieces so an interrupted turn loses no data.
                with ThreadPoolExecutor(max_workers=piece_workers) as pool:
                    futures = {pool.submit(fetch_piece, url, first + offset, length,
                                           pieces / f'{offset:012d}.bin'): (offset, length)
                               for offset, length in jobs}
                    ready = {}
                    for future in as_completed(futures):
                        offset, length = futures[future]
                        ready[offset] = (future.result(), length)
                        previous = have
                        with partial.open('ab') as out:
                            while have in ready:
                                piece, length = ready.pop(have)
                                data = piece.read_bytes()
                                assert len(data) == length
                                out.write(data)
                                out.flush()
                                have += length
                                piece.unlink()
                        if have // (16 * 1024 * 1024) > previous // (16 * 1024 * 1024) or have == entry['size']:
                            print(f'PROGRESS {entry["name"]} {have}/{entry["size"]}', flush=True)
                assert partial.stat().st_size == entry['size']
                partial.replace(target)
                break
            except Exception as exc:
                print(f'RETRY {entry["name"]} attempt={attempt + 1}: {exc}', flush=True)
                if attempt == 3:
                    raise
                time.sleep(2)
    assert target.stat().st_size == entry['size']
    digest = hashlib.sha256()
    with target.open('rb') as inp:
        for block in iter(lambda: inp.read(1024 * 1024), b''):
            digest.update(block)
    result = {'source_archive': archive, 'fixed_record': 19231310, 'source_url': url,
              'zip_member': entry, 'path': str(target), 'sha256': digest.hexdigest(),
              'gzip_crc_checked_by': 'traffic parser reads entire gzip stream'}
    target.with_suffix('.manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'READY {target.name} bytes={target.stat().st_size} sha256={digest.hexdigest()}', flush=True)
    return result


if __name__ == '__main__':
    RAW.mkdir(parents=True, exist_ok=True)
    listing = json.loads((OLD / 'remote_zip_directories.json').read_text(encoding='utf-8'))
    wanted = {f'tracks_2025-05-{day}.csv.gz' for day in range(25, 32)} | {'tracks_2025-06-01.csv.gz'}
    jobs = [(archive, entry) for archive in ('tracks_2025_05.zip', 'tracks_2025_06.zip')
            for entry in listing[archive] if entry['name'] in wanted]
    assert len(jobs) == 8 and {entry['name'] for _, entry in jobs} == wanted
    # Start with the reusable Sunday and then download independent day members.
    jobs.sort(key=lambda item: (item[1]['name'] != 'tracks_2025-06-01.csv.gz', item[1]['name']))
    print(f'Preparing {len(jobs)} daily files, {sum(e["size"] for _, e in jobs)} bytes including reused sample', flush=True)
    results = []
    for job in jobs:
        results.append(download(*job))
        (ROOT / 'download_manifest.json').write_text(json.dumps(sorted(results, key=lambda r: r['path']), indent=2), encoding='utf-8')
    print('ALL_EIGHT_FILES_READY', flush=True)
