"""Extract evidence for a trajectory-based review of A3 category disagreements."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.online_counting import ARMS, extract_track_events

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiment/reports/v1"
GROUPS = {
    "confirmed_reference_disagreement": 4,
    "reference_vehicle_not_confirmed": 4,
    "ordinary_confirmed_vehicle": 2,
}
COLS = ["object_id", "timestamp_ms", "lon_deg", "lat_deg", "speed_ms", "length_m",
        "width_m", "height_m", "det_points_count", "tracking_status", "object_class"]


def select_cases(protocol):
    cases = pd.read_csv(PILOT / "targeted_replay_cases.csv.gz")
    cases = cases[["source", "object_id", "categories"]].drop_duplicates()
    cases["partition_date"] = cases.source.str[7:17]
    start = protocol["evaluation_start_utc"][:10]
    end = protocol["evaluation_end_utc_exclusive"][:10]
    cases = cases.loc[cases.partition_date.ge(start) & cases.partition_date.lt(end)]
    selected = []
    for category, per_day in GROUPS.items():
        matches = cases[cases.categories.str.split(";").map(lambda keys: category in keys)]
        selected.append(matches.sort_values("object_id").groupby("source").head(per_day)
                        .assign(sample_group=category))
    samples = pd.concat(selected, ignore_index=True)
    assert not samples.duplicated(["source", "object_id"]).any()
    assert len(samples) == 7 * sum(GROUPS.values())
    assert samples.groupby(["source", "sample_group"]).size().unstack().eq(GROUPS).all().all()
    samples["sort_key"] = samples.object_id.map(
        lambda value: hashlib.sha256(f"category-review-v1:{value}".encode()).hexdigest())
    samples = samples.sort_values("sort_key").reset_index(drop=True)
    samples["case_id"] = [f"C{i:02d}" for i in range(1, len(samples) + 1)]
    return samples.drop(columns=["sort_key", "categories"])


def read_tracks(path, selected_ids, expected_hash):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"Unexpected raw archive hash for {path}")
    pieces = []
    for chunk in pd.read_csv(path, usecols=COLS, chunksize=500_000):
        part = chunk.loc[chunk.object_id.isin(selected_ids)]
        if not part.empty:
            pieces.append(part)
        if chunk.object_id.iloc[-1] > max(selected_ids):
            break
    found = pd.concat(pieces, ignore_index=True)
    assert set(found.object_id) == set(selected_ids), path
    assert len(found) == len(found.drop_duplicates(["object_id", "timestamp_ms"]))
    return found


def measure(track):
    stable = track[track.tracking_status.eq("TRACKING")]
    assert len(stable) > 0 and stable[["lon_deg", "lat_deg", "timestamp_ms"]].notna().all().all()
    t = stable.timestamp_ms.to_numpy(np.int64)
    lat, lon = stable.lat_deg.to_numpy(), stable.lon_deg.to_numpy()
    dx = np.diff(lon) * 111_320 * np.cos(np.deg2rad(lat[0]))
    dy = np.diff(lat) * 111_320
    steps = np.hypot(dx, dy)
    q = stable[["length_m", "width_m", "height_m", "speed_ms", "det_points_count"]].quantile([.1, .5, .9])
    stats = {
        "tracking_points": len(stable), "seconds": (t[-1] - t[0]) / 1000,
        "path_m": steps.sum(), "net_m": np.hypot(dx.sum(), dy.sum()),
        "largest_step_m": np.max(steps) if len(steps) else 0,
        "tracking_gaps_gt_500ms": np.sum(np.diff(t) > 500),
    }
    for col in q:
        for qi, metric in zip(q.index, ("p10", "median", "p90")):
            stats[f"{col}_{metric}"] = q.loc[qi, col]
    return stats


def audit(raw_dir, output_dir):
    protocol = json.loads((PILOT / "frozen_protocol.json").read_text(encoding="utf-8"))
    start = pd.Timestamp(protocol["evaluation_start_utc"])
    end = pd.Timestamp(protocol["evaluation_end_utc_exclusive"])
    index = json.loads((ROOT / "data/processed/sitpet_v1_1/raw_tracks_index.json").read_text(encoding="utf-8"))
    hashes = {item["name"]: item["sha256"] for item in index}
    layout = ROOT / "data/raw/sitpet/layout/movement_relation_geofences.geojson"
    features = json.loads(layout.read_text(encoding="utf-8"))["features"]
    areas = {f["properties"]["name"]: np.array(f["geometry"]["coordinates"][0]) for f in features}
    polygons = {arm: areas[f"{arm}_in"] for arm in ARMS}
    parts, results = [], []
    for name, selected in select_cases(protocol).groupby("source", sort=True):
        found = read_tracks(raw_dir / name, selected.object_id.tolist(), hashes[name])
        found = found.merge(selected, on="object_id", validate="many_to_one")
        parts.append(found)
        events = extract_track_events(found.sort_values(["object_id", "timestamp_ms"]), polygons, protocol).set_index("object_id")
        for key, group in found.groupby("object_id"):
            row, event = group.iloc[0], events.loc[key]
            timestamp = pd.to_datetime(event.event_time_ms, unit="ms", utc=True)
            confirmed, reference = event.confirmed_at_ms >= 0, bool(event.reference_vehicle)
            expected = {
                "confirmed_reference_disagreement": (True, False),
                "reference_vehicle_not_confirmed": (False, True),
                "ordinary_confirmed_vehicle": (True, True),
            }[row.sample_group]
            assert (confirmed, reference) == expected and start <= timestamp < end, (key, timestamp)
            labels = group.loc[group.tracking_status.eq("TRACKING"), "object_class"].value_counts()
            results.append({
                "case_id": row.case_id, **measure(group),
                "object_id": key, "source": name, "sample_group": row.sample_group,
                "entry_utc": timestamp.isoformat(), "arm": event.arm,
                "a3_confirmed": confirmed, "archive_reference_vehicle": reference,
                **{f"tracking_votes_{label}": int(labels.get(label, 0))
                   for label in ("vehicle", "two-wheeler", "pedestrian", "misc")},
            })
        print(f"{name}: {len(selected)} cases / {len(found)} trajectory points", flush=True)
    evidence = pd.DataFrame(results).sort_values("case_id")
    tracks = pd.concat(parts).sort_values(["case_id", "timestamp_ms"])
    assert set(evidence.case_id) == set(tracks.case_id) and len(evidence) == 70
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence.to_csv(output_dir / "sample_evidence.csv", index=False, float_format="%.5f")
    tracks[["case_id", *COLS]].to_csv(output_dir / "sample_tracks.csv.gz", index=False,
                                     compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    audit(args.raw_dir, args.output_dir)
