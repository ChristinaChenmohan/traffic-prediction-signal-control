"""Assess main-junction turn identifiability in the two SHA-checked training partitions."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd


DAYS = ("2025-04-08", "2025-04-12")
ARMS = ("north", "east", "south", "west")
MOVEMENTS = ("u_turn", "left", "straight", "right")
MAX_INT = np.iinfo(np.int64).max
FIELDS = ["object_id", "timestamp_ms", "tracking_status", "object_class", "lon_deg", "lat_deg"]
# Vertices are from the three detector lines in group_b/results/nw_slip_lane_audit.
SLIP_STRIP = np.array([
    [13.06414543354, 47.80995199031], [13.06404078857, 47.80991863155],
    [13.06396230541, 47.80990108059], [13.06396230205, 47.80985627190],
    [13.06404078383, 47.80985537222], [13.06414542867, 47.80988697378],
])
ORIGIN = np.array([13.064, 47.8096])
METRES = np.array([111320.0 * math.cos(math.radians(ORIGIN[1])), 111320.0])


def complete_id_blocks(path):
    remainder = pd.DataFrame()
    for chunk in pd.read_csv(path, usecols=FIELDS, chunksize=300_000):
        block = pd.concat([remainder, chunk], ignore_index=True)
        ids = block.object_id.to_numpy()
        split = np.searchsorted(ids, ids[-1])
        if split:
            yield block.iloc[:split]
        remainder = block.iloc[split:].copy()
    if not remainder.empty:
        yield remainder


def inner_crosswalk_lines(zones):
    # Four half-planes bounded by the junction-facing long edge of each zebra.
    # Their intersection is a core inside the arms, distinct from the publication polygon.
    shapes = [(zones["zebra_" + a][:-1] - ORIGIN) * METRES for a in ARMS]
    center = np.mean([p.mean(axis=0) for p in shapes], axis=0)
    lines = []
    for p in shapes:
        vectors = np.roll(p, -1, axis=0) - p
        lengths = np.linalg.norm(vectors, axis=1)
        candidates = []
        for j in np.argsort(lengths)[-2:]:
            normal = np.array([-vectors[j, 1], vectors[j, 0]]) / lengths[j]
            distance = np.dot(center - p[j], normal)
            candidates.append((abs(distance), p[j], np.sign(distance) * normal))
        _, position, normal = min(candidates, key=lambda v: v[0])
        lines.append((position, normal))
    return lines


def classify(ms, xy, is_vehicle, arm, incoming, outgoing, core, strip, normals, slip_times):
    # Each array starts at the exact B-label event for this ID. Return at most one movement.
    t0 = ms[0]
    if slip_times is not None:
        start, end = slip_times
        if start <= t0 <= end:
            return "entry_on_confirmed_slip", None, None
    elapsed = np.diff(ms)
    jump = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    breaks = np.flatnonzero((elapsed > 1000) | (elapsed < 0) | (jump > 1.5 + 35 * elapsed / 1000))
    stop = np.searchsorted(ms, t0 + 240_000, side="right")
    if len(breaks):
        stop = min(stop, int(breaks[0]) + 1)
    out = outgoing[:stop]
    # Two consecutive, time-distinct stable points confirm the first outlet.
    candidates = np.flatnonzero((out[1:] >= 0) & (out[1:] == out[:-1]) & (np.diff(ms[:stop]) > 0))
    if not len(candidates):
        return "no_continuous_outlet", None, None
    j = int(candidates[0])
    dest = int(out[j])
    if slip_times is not None and t0 <= slip_times[1] and ms[j + 1] >= slip_times[0]:
        return "overlaps_confirmed_slip", None, None
    if np.any(strip[:j + 2]):
        return "possible_slip_overlap", None, None
    if np.any((incoming[:j + 1] >= 0) & (incoming[:j + 1] != arm)):
        return "other_inlet_before_outlet", None, None
    inside = np.flatnonzero(core[1:j]) + 1
    if len(inside) < 2 or ms[inside[0]] == ms[inside[-1]]:
        return "no_main_core_evidence", None, None
    if np.any(incoming[inside[0] + 1:j + 1] == arm):
        return "returned_to_inlet", None, None
    inward = np.dot(xy[inside[0]] - xy[0], normals[arm])
    outward = np.dot(xy[j + 1] - xy[inside[-1]], -normals[dest])
    if min(inward, outward) < 1.0:
        return "unclear_orientation", None, None
    if np.mean(is_vehicle[:j + 2]) <= .5:
        return "pass_class_uncertain", None, None
    movement = MOVEMENTS[(dest - arm) % len(ARMS)]
    return movement, ARMS[dest], int(ms[j])


def examine_day(date, path, origins, slip, zones, lines, contains, expected_hash):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"Raw hash mismatch for {date}")
    windows = (origins.loc[date].index.as_unit("ms").asi8 // 900_000).tolist()
    normals = [n for _, n in lines]
    records = []
    last_id = -1
    for block in complete_id_blocks(path):
        ids = block.object_id.to_numpy()
        if ids[0] <= last_id or np.any(np.diff(ids) < 0):
            raise ValueError("Daily partition is not sorted by ID")
        last_id = ids[-1]
        points = block.loc[block.tracking_status.eq("TRACKING")]
        if points.empty:
            continue
        ids = points.object_id.to_numpy()
        raw_times = points.timestamp_ms.to_numpy()
        ms = raw_times.astype(np.int64)
        if not np.array_equal(raw_times, ms):
            raise ValueError("Non-integral timestamp in stable tracking stream")
        starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
        ends = np.r_[starts[1:], len(ms)]
        is_vehicle = points.object_class.eq("vehicle").to_numpy()
        majority = np.add.reduceat(is_vehicle.astype(int), starts) * 2 > ends - starts
        lon, lat = points.lon_deg.to_numpy(), points.lat_deg.to_numpy()
        local = (np.column_stack((lon, lat)) - ORIGIN) * METRES
        core = np.logical_and.reduce([(local[:, 0]-p[0])*n[0] + (local[:, 1]-p[1])*n[1] > 0 for p,n in lines])
        strip = contains(lon, lat, SLIP_STRIP)
        first = np.empty((len(starts), 4), dtype=np.int64)
        incoming = np.full(len(ms), -1, dtype=np.int8)
        outgoing = np.full(len(ms), -1, dtype=np.int8)
        for a, arm in enumerate(ARMS):
            in_mask = contains(lon, lat, zones[arm + "_in"])
            first[:, a] = np.minimum.reduceat(np.where(in_mask, ms, MAX_INT), starts)
            incoming[in_mask & (incoming == -1)] = a
            out_mask = contains(lon, lat, zones[arm + "_out"])
            outgoing[out_mask & (outgoing == -1)] = a
        chosen_arm = first.argmin(axis=1)
        onset = first[np.arange(len(starts)), chosen_arm]
        for k in np.flatnonzero(majority & np.isin(onset // 900_000, windows)):
            arm = int(chosen_arm[k])
            lower = starts[k] + np.searchsorted(ms[starts[k]:ends[k]], onset[k])
            part = slice(lower, ends[k])
            oid = int(ids[lower])
            if incoming[lower] != arm:
                raise ValueError(f"Inlet reconstruction disagrees for {oid}")
            status, dest, exit_ms = classify(ms[part], local[part], is_vehicle[part], arm, incoming[part],
                outgoing[part], core[part], strip[part], normals, slip.get(oid))
            records.append((date, oid, int(onset[k]), ARMS[arm], status, dest, exit_ms, oid in slip))
    return pd.DataFrame(records, columns=["date_utc", "object_id", "first_in_ms", "in_arm",
        "classification", "out_arm", "first_out_ms", "also_seen_on_slip"])


def summarize(ledger):
    rows = []
    for scope, group in [*ledger.groupby("date_utc"), ("combined", ledger)]:
        for arm in ARMS:
            part = group.loc[group.in_arm.eq(arm)]
            counts = part.classification.value_counts()
            row = dict(period=scope, in_arm=arm, B_entries=len(part))
            for label in ["left", "straight", "right", "u_turn", "entry_on_confirmed_slip"]:
                row[label] = int(counts.get(label, 0))
            n = sum(row[k] for k in ["left", "straight", "right"])
            row["classified_main_LSR"] = n
            row["unresolved"] = len(part) - n - row["u_turn"] - row["entry_on_confirmed_slip"]
            row["coverage_pct"] = round(100 * n / len(part), 2)
            for name in ["left", "straight", "right"]:
                row[name + "_pct_of_classified"] = round(100 * row[name] / n, 2) if n else None
            rows.append(row)
    return pd.DataFrame(rows)


def plot_north_to_west(repo, raw_dir, ledger, output):
    """Draw the two confirmed April 12 north-to-west main-junction tracks on the source map."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(repo / "group_b/simulation"))
    from slip_passages import load_map, topixels

    _, _, im, ref, coeff, _ = load_map(repo)
    rare = ledger.loc[ledger.in_arm.eq("north") & ledger.out_arm.eq("west")].set_index("object_id")
    if set(rare.date_utc) != {"2025-04-12"} or len(rare) != 2:
        raise ValueError("The two-day reference tracks differ from the published cases")
    raw = raw_dir / "tracks_2025-04-12.csv.gz"
    fields = ["object_id","timestamp_ms","object_class","tracking_status","lon_deg","lat_deg","length_m","speed_ms","width_m"]
    parts = []
    for c in pd.read_csv(raw, usecols=fields, chunksize=500000):
        match = c.loc[c.object_id.isin(rare.index) & c.tracking_status.eq("TRACKING")]
        if len(match):
            parts.append(match)
    data = pd.concat(parts)
    fig, axes = plt.subplots(1,len(rare),figsize=(9,4.7),squeeze=False)
    for ax, (oid, row) in zip(axes[0],rare.iterrows()):
        pts = data.loc[data.object_id.eq(oid) & data.timestamp_ms.between(row.first_in_ms, row.first_out_ms)]
        px,py = topixels(pts.lon_deg.to_numpy(),pts.lat_deg.to_numpy(),ref,coeff)
        ax.imshow(im,alpha=.6)
        ax.plot(px,py,color="#00746b",linewidth=2)
        ax.scatter([px[0]],[py[0]],color="#292e72",marker="o")
        ax.scatter([px[-1]],[py[-1]],color="#ad3441",marker="D")
        ax.set(xlim=(245,685),ylim=(540,145))
        ax.set_axis_off()
        ax.set_title(f"ID {oid}")
        print(oid, "n=",len(pts), "vehicle_fraction=",pts.object_class.eq("vehicle").mean(),
              "speed/length/width_med=",pts[["speed_ms","length_m","width_m"]].median().to_dict(),
              "seconds=",(row.first_out_ms-row.first_in_ms)/1000, flush=True)
    fig.suptitle("North entry to west exit via main junction | April 12 UTC")
    fig.text(.05,.045,"Circle: first inlet hit. Diamond: first outlet hit.  Source: SIT-PET v1.1 (Steinmaßl, Rehrl, Vornberger; CC BY 4.0).")
    fig.savefig(output/"north_to_west_examples.png",dpi=145,bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "group_a/research/sitpet_week_validation/traffic"))
    from audit_traffic import contains
    root = args.repo
    geofences = json.loads((root / "data/raw/sitpet/layout/movement_relation_geofences.geojson").read_text())
    zones = {p["properties"]["name"]: np.array(p["geometry"]["coordinates"][0]) for p in geofences["features"]}
    manifest = json.loads((root / "data/processed/sitpet_v1_1/raw_tracks_index.json").read_text())
    digests = {m["date_utc"]: m["sha256"] for m in manifest}
    train = pd.read_csv(root / "data/training/sitpet_asof_v1/y_train.csv.gz", index_col=0, parse_dates=True)
    prior = pd.read_csv(root / "group_b/results/nw_slip_lane_audit/vehicle_ledger.csv")
    slips = {int(r.object_id): (pd.Timestamp(r.pass_start_utc).as_unit("ms").value // 1_000_000,
                                pd.Timestamp(r.pass_end_utc).as_unit("ms").value // 1_000_000)
             for r in prior.itertuples()}
    ledgers = []
    for day in DAYS:
        ledger = examine_day(day, args.raw_dir / f"tracks_{day}.csv.gz", train, slips, zones,
                             inner_crosswalk_lines(zones), contains, digests[day])
        ledgers.append(ledger)
        print(day, ledger.classification.value_counts().to_dict(), flush=True)
    ledger = pd.concat(ledgers, ignore_index=True)
    ledger["first_out_ms"] = ledger.first_out_ms.astype("Int64")
    ledger["origin_utc"] = pd.to_datetime(ledger.first_in_ms, unit="ms", utc=True).dt.floor("15min")
    if ledger.duplicated(["date_utc", "object_id"]).any():
        raise ValueError("Non-unique label event")
    for day in DAYS:
        day_counts = ledger.loc[ledger.date_utc.eq(day)].groupby(["origin_utc","in_arm"]).size().unstack(fill_value=0)
        targets = train.loc[day]
        for arm in ARMS:
            np.testing.assert_array_equal(day_counts[arm].reindex(targets.index,fill_value=0),targets[arm+"_target_first_touch"])
    expected = set(prior.loc[prior.counted_in_B_y_train,"object_id"])
    if set(ledger.loc[ledger.also_seen_on_slip, "object_id"]) != expected:
        raise ValueError("Prior audit and new B entries disagree")
    args.output.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(args.output / "entry_audit.csv.gz", index=False)
    summary = summarize(ledger)
    summary.to_csv(args.output / "direction_summary.csv", index=False)
    plot_north_to_west(root, args.raw_dir, ledger, args.output)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
