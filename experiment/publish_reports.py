"""Copy compact reproducible results into versioned reports; keep raw/event caches local."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("v1", "v2", "all"), default="all")
    args = parser.parse_args()
    for group in (("v1", "v2") if args.group == "all" else (args.group,)):
        source = ROOT / "experiment/work" / group
        destination = ROOT / "experiment/reports" / group
        if not (source / "REPORT.md").is_file():
            raise FileNotFoundError("Run the experiment before publishing reports: " + group)
        destination.mkdir(parents=True, exist_ok=True)
        provenance = destination / "provenance"
        provenance.mkdir(exist_ok=True)
        for path in source.iterdir():
            if path.is_file() and path.name != "artifact_manifest.json":
                shutil.copy2(path, destination / path.name)
        shutil.copytree(source / "figures", destination / "figures", dirs_exist_ok=True)
        shutil.copy2(source / "artifact_manifest.json", provenance / "full_run_manifest.json")
        for path in (source / "partitions").glob("*.json"):
            shutil.copy2(path, provenance / path.name)
        # Published text uses stable LF bytes across Windows/Linux checkouts.
        # Full-run receipts still describe the original local cache bytes.
        for path in destination.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".md", ".csv"):
                path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        files = {path.relative_to(destination).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in sorted(destination.rglob("*")) if path.is_file() and path.name != "artifact_manifest.json"}
        (destination / "artifact_manifest.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Published {group}: {len(files)} compact artifacts; per-track cache excluded", flush=True)


if __name__ == "__main__":
    main()
