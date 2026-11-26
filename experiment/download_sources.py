"""Fetch only the six predeclared April context/evaluation files, using ZIP ranges."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("v1", "v2", "all"), default="v2")
    args = parser.parse_args()
    config = json.loads((ROOT / "experiment/configs/online_counting_v2.json").read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("sitpet_limited_download", ROOT / "group_a/research/sitpet_three_months/download.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    downloader = module.download_week
    downloader.range_request = module.rate_limited_request
    downloader.RAW = ROOT / "experiment/raw"
    downloader.RAW.mkdir(parents=True, exist_ok=True)
    listing = json.loads((downloader.OLD / "remote_zip_directories.json").read_text(encoding="utf-8"))
    expected = {r["name"]: r for r in json.loads((ROOT / "data/processed/sitpet_v1_1/raw_tracks_index.json").read_text(encoding="utf-8"))}
    dates = (config["existing_source_dates"] if args.group == "v1" else config["new_source_dates"]
             if args.group == "v2" else config["existing_source_dates"] + config["new_source_dates"])
    wanted = {f"tracks_{day}.csv.gz" for day in dates}
    entries = [(archive, entry) for archive, members in listing.items() for entry in members if entry["name"] in wanted]
    if {e["name"] for _, e in entries} != wanted:
        raise ValueError("Fixed ZIP index does not contain exactly the predeclared source members")
    print(f"Limited source set: {len(entries)} files / {sum(e['size'] for _, e in entries):,} bytes", flush=True)
    def fetch(job):
        archive, entry = job
        shared = ROOT / "data/raw/sitpet/tracks" / entry["name"]
        if shared.is_file():
            import hashlib
            with shared.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected[entry["name"]]["sha256"]:
                raise ValueError("Shared source hash mismatch")
            print("REUSE", entry["name"], flush=True)
            return {"path": shared.relative_to(ROOT).as_posix(), "sha256": digest, "source_archive": archive}
        result = downloader.download(archive, entry, chunk_bytes=16 * 1024 * 1024, piece_workers=4)
        if result["sha256"] != expected[entry["name"]]["sha256"]:
            raise ValueError("Published SHA256 mismatch: " + entry["name"])
        return result
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(fetch, entry) for entry in entries]
        for job in as_completed(jobs):
            results.append(job.result())
    output = ROOT / "experiment/work" / args.group
    output.mkdir(parents=True, exist_ok=True)
    (output / "download_manifest.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"All {len(entries)} requested source dates verified", flush=True)


if __name__ == "__main__":
    main()
