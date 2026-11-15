"""Resume SIT-PET v1.1 downloads for April–June or all public months."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from threading import Lock
import time
from urllib.error import HTTPError

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent / 'sitpet_week_validation'
FULL = HERE.parent / 'sitpet_full_public'
sys.path.insert(0, str(WEEK))
import download_week


request_slot = Lock()
next_request = 0.0
original_request = download_week.range_request


def rate_limited_request(url, first, last):
    global next_request
    for retry in range(4):
        while True:
            with request_slot:
                now = time.monotonic()
                delay = next_request - now
                if delay <= 0:
                    # Zenodo currently advertises 133 requests/minute on these files.
                    next_request = now + 0.55
                    break
            time.sleep(delay)
        try:
            return original_request(url, first, last)
        except HTTPError as error:
            if error.code != 429 or retry == 3:
                raise
            wait = max(1, int(error.headers.get('Retry-After', '60')))
            error.close()
            with request_slot:
                next_request = max(next_request, time.monotonic() + wait)
            print('ZENODO_RATE_LIMIT wait_s', wait, flush=True)


def main(full=False, chunk_mib=16):
    listing = json.loads((download_week.OLD / 'remote_zip_directories.json').read_text())
    first_month = 1 if full else 3
    first_day = '2025-01-01' if full else '2025-03-31'
    archives = [f'tracks_2025_{month:02d}.zip' for month in range(first_month, 7)]
    entries = [(archive, entry) for archive in archives
               for entry in listing[archive] if entry['name'] >= f'tracks_{first_day}.csv.gz']
    assert len(entries) == (181 if full else 92)
    download_week.range_request = rate_limited_request
    download_week.RAW = (FULL if full else HERE) / 'raw'
    download_week.RAW.mkdir(parents=True, exist_ok=True)
    missing, failed = [], []
    reuse = (WEEK, HERE, FULL)

    def reuse_file(entry):
        originals = [root / 'raw' / entry['name'] for root in reuse]
        found = any(path.with_suffix('.manifest.json').is_file() and path.is_file()
                    and path.stat().st_size == entry['size'] for path in originals)
        if found:
            print('REUSE', entry['name'], flush=True)
        return found

    def fetch(archive, entry):
        # A parallel earlier-period run may finish a reusable day while this waits.
        if not reuse_file(entry):
            download_week.download(archive, entry, chunk_mib * 1024 * 1024, piece_workers=5)

    for archive, entry in entries:
        if not reuse_file(entry):
            missing.append((archive, entry))
    print('DOWNLOAD', len(missing), 'files;', sum(entry['size'] for _, entry in missing), 'bytes', flush=True)
    with ThreadPoolExecutor(max_workers=20) as pool:
        jobs = {pool.submit(fetch, archive, entry): entry['name']
                for archive, entry in missing}
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as error:
                failed.append(jobs[job])
                print('FAILED', jobs[job], error, flush=True)
    if failed:
        raise SystemExit('Retry to resume: ' + ', '.join(failed))
    print(f'ALL_{len(entries)}_FILES_READY', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Process all six public months, January–June 2025')
    parser.add_argument('--chunk-mib', type=int, choices=(4, 16), default=16, help='Use smaller ranges when retrying stalled files')
    args = parser.parse_args()
    main(args.full, args.chunk_mib)
