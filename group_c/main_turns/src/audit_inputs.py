"""Reconcile the selected May hours to the original first-inlet counts and isolate NW bypass passages."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from fetch_train import fetch_member


def selection(repo):
    frozen = json.loads((repo / "group_b/pedestrian/batch/selection.json").read_text())
    hours = frozen["hours"]
    if Counter(h["group"] for h in hours) != {"peak": 4, "regular": 4, "high_ped": 4}:
        raise ValueError("Unexpected frozen selection")
    if (
        frozen["seeds"] != list(range(42, 52))
        or len({h["start"][:10] for h in hours}) != 12
    ):
        raise ValueError("Unexpected seed range or repeated dates")
    if any(
        not s.startswith("2025-05-") for h in hours for s in [h["start"], *h["origins"]]
    ):
        raise ValueError("Inputs must be in the May validation split")
    return frozen


def write_rows(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_one(repo, raw, cache, hour, sha):
    import pandas as pd
    from train_passages import process_day

    start = hour["start"]
    date = start[:10]
    process_day(repo, raw, cache, date, sha, True, validation_start=start)
    entries = pd.read_csv(cache / (date + ".csv.gz"))
    if entries.object_id.duplicated().any():
        raise ValueError("Duplicate first-inlet ID")
    entries["origin"] = pd.to_datetime(
        entries.first_in_ms, unit="ms", utc=True
    ).dt.floor("15min")
    events = pd.read_csv(cache / (date + "_slip.csv"))
    events = events.merge(
        entries[["object_id", "in_arm", "classification"]],
        on="object_id",
        how="left",
        validate="many_to_one",
    )
    on_segment = (
        events.first_in_ms.between(events.start_ms, events.end_ms)
        & events.in_arm.notna()
    )
    confirmed = set(
        events.loc[on_segment & events.evidence.eq("three_gates"), "object_id"]
    )
    if confirmed != set(
        entries.loc[entries.classification.eq("entry_on_confirmed_slip"), "object_id"]
    ):
        raise ValueError("Bypass attribution disagrees with passage times")
    cells = []
    for w, (stamp, flow) in enumerate(zip(hour["origins"], hour["vehicles"])):
        for arm, v in flow.items():
            sample = entries[
                (entries.origin == pd.Timestamp(stamp)) & (entries.in_arm == arm)
            ]
            if len(sample) != v["actual"]:
                raise ValueError(f"First-inlet total mismatch at {stamp} {arm}")
            excluded = int(sample.object_id.isin(confirmed).sum())
            cells.append(
                dict(
                    hour_utc=start,
                    group=hour["group"],
                    origin_utc=stamp,
                    window=w,
                    arm=arm,
                    B_entries=len(sample),
                    confirmed_slip=excluded,
                    main_demand=len(sample) - excluded,
                    people=hour["pedestrians"][w][arm],
                    raw_sha256=sha,
                )
            )
    events.insert(0, "hour_utc", start)
    events["first_inlet_on_this_passage"] = on_segment
    # Keep integer timestamps for the few passages whose ID never touched an inlet.
    events["first_in_ms"] = events.first_in_ms.astype("Int64")
    records = events.astype(object).where(events.notna(), "").to_dict("records")
    return cells, records, list(events.columns)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fetch", "audit"])
    for key in ["repo", "raw", "cache", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    repo, raw, cache, out = (
        getattr(args, n).resolve() for n in ["repo", "raw", "cache", "out"]
    )
    for folder in [raw, cache, out]:
        folder.mkdir(exist_ok=True, parents=True)
    hours = selection(repo)["hours"]
    days = {h["start"][:10] for h in hours}
    manifest = {
        r["date_utc"]: r
        for r in json.loads(
            (repo / "data/processed/sitpet_v1_1/raw_tracks_index.json").read_text()
        )
        if r["date_utc"] in days
    }
    if set(manifest) != days:
        raise ValueError("Missing selected raw partitions")
    if args.stage == "fetch":
        directory = json.loads(
            (
                repo
                / "group_a/research/dataset_search_round2/trajectory_evidence/remote_zip_directories.json"
            ).read_text()
        )
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = [
                pool.submit(fetch_member, r, directory, raw, None, validation_days=days)
                for r in manifest.values()
            ]
            for job in as_completed(jobs):
                job.result()
        return
    cells, passages = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(
                audit_one, repo, raw, cache, h, manifest[h["start"][:10]]["sha256"]
            )
            for h in hours
        ]
        for job in as_completed(jobs):
            window_rows, slips, fields = job.result()
            cells.extend(window_rows)
            passages.extend(slips)
    write_rows(
        out / "slip_passages.csv",
        sorted(passages, key=lambda s: (s["hour_utc"], s["start_ms"])),
        fields,
    )
    if len(cells) != 192:
        raise ValueError("Expected 192 origin/arm cells")
    write_rows(
        out / "input_audit.csv",
        sorted(cells, key=lambda c: (c["hour_utc"], c["window"], c["arm"])),
    )
    print(
        "Verified 192 first-inlet cells; confirmed bypass entries",
        sum(c["confirmed_slip"] for c in cells),
        flush=True,
    )


if __name__ == "__main__":
    main()
