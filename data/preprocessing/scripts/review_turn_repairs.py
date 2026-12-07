"""Review two repairs against raw TRACKING points; publish separate monthly tables."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import traffic_day as rules

import numpy as np
import pandas as pd


TRACK_COLS = ["object_id", "timestamp_ms", "tracking_status", "object_class", "lon_deg", "lat_deg"]
PATCH_COLS = [
    "object_id",
    "source_day_utc",
    "entry_arm",
    "first_in_ms",
    "exit_arm",
    "turn",
    "repair_method",
    "repair_evidence_at_ms",
    "first_out_ms",
    "outlet_confirmed_at_ms",
    "movement_available_at_ms_assumed",
    "forward_outlet_distance_m",
    "interruption_start_ms",
    "interruption_end_ms",
    "removed_point_ms",
]
METHODS = ("inferred_east_outlet", "observed_after_short_gap", "observed_after_isolated_jump")
MAX_EAST_M = 3.0
MAX_GAP_MS = 1500


def context(reference):
    geometry = reference / "movement_relation_geofences.geojson"
    features = json.loads(geometry.read_text(encoding="utf-8-sig"))["features"]
    zones = {
        f["properties"]["name"]: (np.asarray(f["geometry"]["coordinates"][0]) - rules.ORIGIN)
        * rules.METRES
        for f in features
    }
    geo = {name: poly / rules.METRES + rules.ORIGIN for name, poly in zones.items()}
    lines = rules.core_lines(geo)
    return rules, zones, lines


def candidates(diagnostic_file, terminal_file):
    diag_cols = [
        "object_id",
        "source_day_utc",
        "entry_arm",
        "status",
        "first_in_ms",
        "tracking_points",
        "stop_reason",
        "confirmed_outlet_after_cutoff",
        "later_outlet",
        "first_break_gap_ms",
    ]
    diagnostic = pd.read_csv(diagnostic_file, usecols=diag_cols)
    diagnostic = diagnostic[diagnostic.status.eq("no_continuous_outlet")]
    terminal = pd.read_csv(
        terminal_file,
        usecols=[
            "object_id",
            "core_points_full",
            "nearest_outlet",
            "distance_m",
        ],
    )
    near = terminal.loc[
        terminal.core_points_full.ge(2)
        & terminal.nearest_outlet.eq("east")
        & terminal.distance_m.le(MAX_EAST_M),
        "object_id",
    ]
    east = diagnostic[
        diagnostic.object_id.isin(near)
        & diagnostic.entry_arm.isin(["north", "west"])
        & diagnostic.stop_reason.eq("track_ended_without_confirmed_outlet")
    ]
    interrupted = diagnostic[
        diagnostic.entry_arm.eq("north")
        & diagnostic.stop_reason.isin(["gap_over_1s", "position_jump"])
        & diagnostic.confirmed_outlet_after_cutoff
        & diagnostic.later_outlet.isin(["east", "south", "west"])
        & diagnostic.first_break_gap_ms.le(MAX_GAP_MS)
    ]
    target = pd.concat([east, interrupted], ignore_index=True)
    assert target.object_id.is_unique
    return target


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def forward_distance(point, heading, polygon, rules):
    if rules.contains(point[None, 0], point[None, 1], polygon)[0]:
        return 0.0
    a, b = polygon[:-1], polygon[1:]
    segment = b - a
    denom = cross(heading, segment)
    usable = abs(denom) > 1e-9
    distance = cross((a - point)[usable], segment[usable]) / denom[usable]
    segment_fraction = cross((a - point)[usable], heading) / denom[usable]
    hits = distance[(distance >= 0) & (segment_fraction >= 0) & (segment_fraction <= 1)]
    return float(hits.min()) if len(hits) else float("inf")


def classify(object_id, row, track, rules, zones, lines):
    track = track.sort_values("timestamp_ms", kind="stable")
    if len(track) != row.tracking_points:
        raise ValueError(f"{object_id}: mismatch in archived TRACKING point count")
    track = track.loc[track.timestamp_ms.ge(row.first_in_ms)]
    t = track.timestamp_ms.to_numpy(np.int64)
    lonlat = track[["lon_deg", "lat_deg"]].to_numpy()
    if not len(t) or t[0] != row.first_in_ms or not np.isfinite(lonlat).all():
        raise ValueError(f"{object_id}: cannot reconcile first entry and coordinates")
    xy = (lonlat - rules.ORIGIN) * rules.METRES
    vehicle = track.object_class.eq("vehicle").to_numpy()
    normals = np.array([n for _, n in lines])
    signed = np.column_stack([(xy - p) @ n for p, n in lines])
    core = (signed > 0).all(axis=1)
    entry = rules.ARMS.index(row.entry_arm)
    incoming = np.full(len(t), -1, dtype=np.int8)
    outgoing = incoming.copy()
    for i, arm in enumerate(rules.ARMS):
        for dest, side in ((incoming, "in"), (outgoing, "out")):
            inside = rules.contains(xy[:, 0], xy[:, 1], zones[arm + "_" + side])
            dest[inside & (dest == -1)] = i
    if incoming[0] != entry:
        raise ValueError(f"{object_id}: first entry disagrees with archived geometry")
    strip = rules.contains(lonlat[:, 0], lonlat[:, 1], rules.SLIP_STRIP)
    steps = np.diff(xy, axis=0)
    dt = np.diff(t)
    moves = np.linalg.norm(steps, axis=1)
    bad = (dt > 1000) | (dt < 0) | (moves > 1.5 + 35 * dt / 1000)
    patch = dict.fromkeys(PATCH_COLS)
    patch.update(
        object_id=object_id,
        source_day_utc=row.source_day_utc,
        entry_arm=row.entry_arm,
        first_in_ms=int(t[0]),
        movement_available_at_ms_assumed=int(t[-1] + 200),
    )

    def movement_ok(outlet, boundary, confirmation, ignored=None):
        core_idx = np.flatnonzero(core[1:boundary]) + 1
        if ignored is not None:
            core_idx = core_idx[core_idx != ignored]
        if len(core_idx) < 2 or t[core_idx[0]] == t[core_idx[-1]]:
            return False
        use = np.arange(confirmation + 1) != ignored
        other_in = (incoming[: confirmation + 1] >= 0) & (incoming[: confirmation + 1] != entry)
        returned = incoming[: confirmation + 1] == entry
        returned[: core_idx[0] + 1] = False
        return (
            not ((strip[: confirmation + 1] | other_in | returned) & use).any()
            and vehicle[: confirmation + 1][use].mean() > 0.5
            and np.dot(xy[core_idx[0]] - xy[0], normals[entry]) >= 1.0
            and np.dot(xy[confirmation] - xy[core_idx[-1]], -normals[outlet]) >= 1.0
        )

    if row.stop_reason == "track_ended_without_confirmed_outlet":
        east = rules.ARMS.index("east")
        j = int(np.searchsorted(t, t[-1] - 1000))
        delta = xy[-1] - xy[j]
        motion = np.linalg.norm(delta)
        if (
            bad.any()
            or t[-1] - t[0] > 240_000
            or motion < 1
            or t[-1] - t[j] < 500
            or np.count_nonzero(dt[j:] > 0) < 4
            or np.flatnonzero(signed[-1] < 0).tolist() != [east]
            or ((outgoing >= 0) & (outgoing != east)).any()
            or not movement_ok(east, len(t) - 1, len(t) - 1)
        ):
            return None
        heading = delta / motion
        if np.dot(heading, -normals[east]) < 0.5 or (steps[j:] @ heading).min() < -0.25:
            return None
        distance = forward_distance(xy[-1], heading, zones["east_out"], rules)
        if distance > MAX_EAST_M:
            return None
        patch.update(
            repair_method=METHODS[0],
            repair_evidence_at_ms=int(t[-1]),
            forward_outlet_distance_m=round(distance, 3),
            exit_arm="east",
            turn=rules.TURN_BY_OFFSET[(east - entry) % 4],
        )
        return patch

    broken = np.flatnonzero(bad)
    if not len(broken):
        return None
    k = int(broken[0])
    ignored = None
    if row.stop_reason == "gap_over_1s":
        if not 1000 < dt[k] <= MAX_GAP_MS or k < 2 or k + 3 >= len(t):
            return None
        before = t[k] - t[k - 2]
        after = t[k + 3] - t[k + 1]
        if not (0 < before <= 500 and 0 < after <= 500):
            return None
        v_before = (xy[k] - xy[k - 2]) * (1000 / before)
        v_after = (xy[k + 3] - xy[k + 1]) * (1000 / after)
        speed_limit = min(20.0, max(np.linalg.norm(v_before), np.linalg.norm(v_after)) + 3.0)
        if moves[k] > 1.5 + speed_limit * dt[k] / 1000:
            return None
        if moves[k] > 2.0:
            heading = steps[k] / moves[k]
            if min(np.dot(v_before, heading), np.dot(v_after, heading)) < -1.5:
                return None
        resume = k + 1
        method = METHODS[1]
    else:
        if k + 2 >= len(t) or not bad[k + 1] or not (0 < dt[k] <= 250 and 0 < dt[k + 1] <= 250):
            return None
        bridge_ms = int(dt[k] + dt[k + 1])
        bridge = np.linalg.norm(xy[k + 2] - xy[k])
        if bridge_ms > 400 or bridge > 1.5 + 20 * bridge_ms / 1000:
            return None
        ignored = k + 1
        resume = k + 2
        method = METHODS[2]
    max_index = int(np.searchsorted(t, t[0] + 240_000, side="right"))
    later_breaks = np.flatnonzero(bad[resume:])
    if len(later_breaks):
        max_index = min(max_index, resume + int(later_breaks[0]) + 1)
    hits = (
        np.flatnonzero(
            (outgoing[resume : max_index - 1] >= 0)
            & (outgoing[resume : max_index - 1] == outgoing[resume + 1 : max_index])
            & (dt[resume : max_index - 1] > 0)
        )
        if max_index >= resume + 2
        else []
    )
    if not len(hits):
        return None
    first = resume + int(hits[0])
    outlet = int(outgoing[first])
    observed = np.arange(first + 2) != ignored
    other_out = (outgoing[: first + 2] >= 0) & (outgoing[: first + 2] != outlet)
    if (
        rules.ARMS[outlet] != row.later_outlet
        or (other_out & observed).any()
        or not movement_ok(outlet, first, first + 1, ignored)
    ):
        return None
    patch.update(
        repair_method=method,
        repair_evidence_at_ms=int(t[first + 1]),
        first_out_ms=int(t[first]),
        outlet_confirmed_at_ms=int(t[first + 1]),
        exit_arm=rules.ARMS[outlet],
        turn=rules.TURN_BY_OFFSET[(outlet - entry) % 4],
        interruption_start_ms=int(t[k]),
        interruption_end_ms=int(t[resume]),
        removed_point_ms=int(t[ignored]) if ignored is not None else None,
    )
    return patch


def process_day(raw, reference, day, targets, destination):
    rules, zones, lines = context(reference)
    source = raw / f"tracks_{day}.csv.gz"
    records = {int(row.object_id): row for row in targets.itertuples(index=False)}
    ids = np.array(list(records), dtype=np.int64)
    pieces = []
    for chunk in pd.read_csv(
        source,
        usecols=TRACK_COLS,
        chunksize=500_000,
        dtype={"tracking_status": "category", "object_class": "category"},
    ):
        if chunk.object_id.iloc[0] > ids.max():
            break
        found = chunk.loc[chunk.tracking_status.eq("TRACKING") & chunk.object_id.isin(ids)]
        if not found.empty:
            pieces.append(found)
    groups = pd.concat(pieces, ignore_index=True).groupby("object_id", sort=False)
    if groups.ngroups != len(records):
        raise ValueError(f"{day}: candidate IDs do not reconcile")
    patches = []
    for oid, group in groups:
        patch = classify(int(oid), records[oid], group, rules, zones, lines)
        if patch:
            patches.append(patch)
    p = pd.DataFrame(patches, columns=PATCH_COLS)
    for col in [x for x in PATCH_COLS if x.endswith("_ms")]:
        p[col] = pd.array(p[col], dtype="Int64")
    dest = destination / f"{day}.csv.gz"
    temporary = destination / f"{day}.partial.csv.gz"
    p.to_csv(temporary, index=False)
    temporary.replace(dest)
    return day, len(targets), len(p), p.groupby(["entry_arm", "turn", "repair_method"]).size().to_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, default=Path(__file__).resolve().parents[1] / "raw_reference"
    )
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--terminal-audit", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--day", action="append")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    targets = candidates(args.diagnostics, args.terminal_audit)
    if args.day:
        targets = targets[targets.source_day_utc.isin(args.day)]
        if set(args.day) != set(targets.source_day_utc):
            parser.error("One or more requested days have no candidates")
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(targets.groupby(["entry_arm", "stop_reason"]).size().to_string(), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(process_day, args.raw, args.reference, day, part, args.checkpoint_dir)
            for day, part in targets.groupby("source_day_utc")
            if not (args.checkpoint_dir / f"{day}.csv.gz").is_file()
        ]
        for index, future in enumerate(as_completed(jobs), 1):
            day, wanted, accepted, detail = future.result()
            print(f"{index}/{len(jobs)} {day}: {accepted}/{wanted} {detail}", flush=True)


if __name__ == "__main__":
    main()
