"""Resume byte-range downloads of the four training archives' daily gzip members."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_member(item, directory, out, cache, pilot=False, *, validation_days=()):
    day = item["date_utc"]
    if not (
        "2025-01-01" <= day <= "2025-04-30"
        or pilot and day == "2025-05-01"
        or day.startswith("2025-05-") and day in validation_days
    ):
        raise ValueError(day)
    dest = out / item["name"]
    if dest.exists() and digest(dest) == item["sha256"]:
        return
    src = cache / item["name"] if cache else None
    partial = dest.with_suffix(".partial")
    if src and src.is_file() and digest(src) == item["sha256"]:
        shutil.copyfile(src, partial)
    else:
        entry = next(e for e in directory[item["archive"]] if e["name"] == item["name"])
        # These are stored gzip members with no ZIP extra fields. Verify the local header.
        offset, size = entry["offset"], entry["size"]
        header_size = 30 + len(entry["name"].encode("ascii"))
        pos = partial.stat().st_size if partial.exists() else 0
        if pos > size:
            raise ValueError("Invalid partial download")
        while pos < size:
            start = offset if pos == 0 else offset + header_size + pos
            wanted = min(32 * 1024**2, size - pos)
            end = offset + header_size + pos + wanted - 1
            for attempt in range(8):
                try:
                    url = item["source_url"] + f"?part={start}-{end}"
                    req = urllib.request.Request(
                        url,
                        headers={
                            "Range": f"bytes={start}-{end}",
                            "User-Agent": "SIT-PET-course-project/1.0",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=120) as response:
                        if response.status != 206 or not response.headers.get(
                            "Content-Range", ""
                        ).startswith(f"bytes {start}-{end}/"):
                            raise ValueError(
                                f"Unexpected partial response: {response.status}"
                            )
                        if pos == 0:
                            header = response.read(header_size)
                            if (
                                header[:4] != b"PK\x03\x04"
                                or struct.unpack_from("<H", header, 8)[0] != 0
                                or struct.unpack_from("<HH", header, 26)
                                != (header_size - 30, 0)
                                or header[30:].decode("ascii") != item["name"]
                            ):
                                raise ValueError(
                                    f"Unexpected ZIP header for {day}: {header!r}"
                                )
                        payload = response.read(wanted + 1)
                        if len(payload) != wanted:
                            raise IOError("Truncated range")
                    with partial.open("ab") as stream:
                        stream.write(payload)
                    break
                except (OSError, ValueError) as exc:
                    if attempt == 7 or "ZIP header" in str(exc):
                        raise
                    retry = getattr(exc, "headers", {}) or {}
                    delay = max(
                        int(retry.get("Retry-After", "0"))
                        if retry.get("Retry-After", "0").isdigit()
                        else 0,
                        min(60, 2**attempt),
                    )
                    print(day, "retry", attempt + 1, str(exc)[:120], flush=True)
                    time.sleep(delay)
            pos += wanted
    if digest(partial) != item["sha256"]:
        partial.unlink()
        raise ValueError(f"SHA mismatch for {day}; repeat the download")
    partial.replace(dest)
    print("verified", day, flush=True)


def fill_tail(item, directory, out):
    # Separate partial names allow two resumable workers to meet without sharing open writers.
    final = out / item["name"]
    if final.exists() or final.with_suffix(".partial").exists():
        return
    scratch = out / "tail_download"
    scratch.mkdir(exist_ok=True)
    fetch_member(item, directory, scratch, None)
    local = scratch / item["name"]
    try:
        os.link(local, final)
    except FileExistsError:
        if digest(final) != item["sha256"]:
            raise
    local.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument(
        "--pilot",
        action="store_true",
        help="Get only the May 1 validation partition for a separate demand check",
    )
    p.add_argument(
        "--assist-tail",
        action="store_true",
        help="Fill late-month training files first in separate partials",
    )
    args = p.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(
        (args.repo / "data/processed/sitpet_v1_1/raw_tracks_index.json").read_text()
    )
    directory = json.loads(
        (
            args.repo
            / "group_a/research/dataset_search_round2/trajectory_evidence/remote_zip_directories.json"
        ).read_text()
    )
    train = [r for r in manifest if "2025-01-01" <= r["date_utc"] <= "2025-04-30"]
    if len(train) != 120:
        raise ValueError("Training partition list incomplete")
    if args.pilot:
        train = [r for r in manifest if r["date_utc"] == "2025-05-01"]
    # Interleave months to make sample coverage available early in the pipeline.
    train.sort(
        key=lambda v: (
            0 if args.cache and (args.cache / v["name"]).is_file() else 1,
            v["date_utc"][8:],
            v["date_utc"],
        )
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.assist_tail and not args.pilot:
            futures = [
                pool.submit(fill_tail, r, directory, args.raw)
                for r in reversed(train)
                if int(r["date_utc"][8:]) >= 20
            ]
        else:
            futures = [
                pool.submit(
                    fetch_member, r, directory, args.raw, args.cache, args.pilot
                )
                for r in train
            ]
        for job in concurrent.futures.as_completed(futures):
            job.result()
