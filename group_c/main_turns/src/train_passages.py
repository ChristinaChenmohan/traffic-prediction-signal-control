"""Stream January–April raw tracks and store one first-inlet event per eligible tracking ID."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


GATES = [(470, 150, 224), (390, 188, 260), (330, 208, 259)]
END_MS = int(pd.Timestamp("2025-05-01", tz="UTC").timestamp() * 1000)
ENTRY_FIELDS = [
    "object_id",
    "first_in_ms",
    "in_arm",
    "classification",
    "out_arm",
    "first_out_ms",
    "also_seen_on_slip",
]
SLIP_FIELDS = [
    "object_id",
    "evidence",
    "start_ms",
    "first_gate_ms",
    "last_gate_ms",
    "end_ms",
    "whole_majority_vehicle",
    "first_in_ms",
]


def map_pixels(lon, lat):
    # Affine registration to the official 1063 x 750 schematic (eight motor geofences).
    u, v = (lon - 13.0642) * 1e4, (lat - 47.8097) * 1e4
    return (
        76.4507990621947 * u - 0.005731688782779078 * v + 511.7309379142992,
        -0.03057287271603 * u - 113.81720586243418 * v + 436.79164361595815,
    )


def extend_pass(x, y, t, a, b):
    first, last = a, b
    maximum, minimum = x[a], x[b]
    while first > 0:
        j = first - 1
        dt = (t[first] - t[j]) / 1000
        if (
            dt > 1
            or np.hypot(x[j] - x[first], y[j] - y[first]) > max(14, 330 * dt)
            or maximum - x[j] > 25
        ):
            break
        first = j
        maximum = max(maximum, x[j])
        if x[j] >= 715:
            break
    while last + 1 < len(t):
        j = last + 1
        dt = (t[j] - t[last]) / 1000
        if (
            dt > 1
            or np.hypot(x[j] - x[last], y[j] - y[last]) > max(14, 330 * dt)
            or x[j] - minimum > 25
        ):
            break
        last = j
        minimum = min(minimum, x[j])
        if x[j] <= 235:
            break
    return first, last


def slip_passes(x, y, t, vehicle):
    dt = np.diff(t)
    continuous = (dt > 0) & (dt <= 1000) & (np.hypot(np.diff(x), np.diff(y)) < 120)
    gates = []
    for gx, lo, hi in GATES:
        ix = np.flatnonzero(continuous & (x[:-1] >= gx) & (x[1:] < gx)) + 1
        yhit = y[ix - 1] + (gx - x[ix - 1]) / (x[ix] - x[ix - 1]) * (y[ix] - y[ix - 1])
        gates.append(ix[(yhit >= lo) & (yhit <= hi)])
    spans = []
    for a in gates[0]:
        mid = gates[1][gates[1] > a]
        if not len(mid):
            continue
        last = gates[2][gates[2] > mid[0]]
        if not len(last):
            continue
        b = int(last[0])
        if (
            continuous[a:b].all()
            and vehicle[a : b + 1].mean() > 0.5
            and not any(l <= a <= r for _, l, r in spans)
        ):
            spans.append(("three_gates", int(a), b))
    # Keep incomplete moving segments separate from confirmed three-gate passages.
    gx, lo, hi = np.array(GATES[::-1]).T
    inner = np.flatnonzero(
        (x >= gx[0])
        & (x <= gx[-1])
        & (y >= np.interp(x, gx, lo) + 3)
        & (y <= np.interp(x, gx, hi) - 3)
    )
    for run in np.split(
        inner, np.flatnonzero((np.diff(inner) > 1) | (np.diff(t[inner]) > 1000)) + 1
    ):
        if len(run) < 2:
            continue
        advance = np.maximum.accumulate(x[run]) - x[run]
        p = int(np.argmax(advance))
        if advance[p] < 60:
            continue
        a, b = int(run[np.argmax(x[run[: p + 1]])]), int(run[p])
        if (
            any(a <= r and b >= l for _, l, r in spans)
            or vehicle[a : b + 1].mean() <= 0.5
        ):
            continue
        spans.append(("partial", a, b))
    result = []
    for typ, a, b in sorted(spans, key=lambda s: s[1]):
        l, r = extend_pass(x, y, t, a, b)
        result.append((typ, int(t[l]), int(t[a]), int(t[b]), int(t[r])))
    return result


def process_day(repo, raw, cache, date, digest, validation_hour=False, *, validation_start=None):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / "group_c/turn_assessment"))
    sys.path.insert(0, str(repo / "group_a/research/sitpet_week_validation/traffic"))
    from assess_turns import (
        ARMS,
        METRES,
        ORIGIN,
        SLIP_STRIP,
        classify,
        complete_id_blocks,
        inner_crosswalk_lines,
    )
    from audit_traffic import contains

    source = raw / f"tracks_{date}.csv.gz"
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA {date}")
    features = json.loads(
        (
            repo / "data/raw/sitpet/layout/movement_relation_geofences.geojson"
        ).read_text()
    )["features"]
    zones = {
        p["properties"]["name"]: np.array(p["geometry"]["coordinates"][0])
        for p in features
    }
    lines = inner_crosswalk_lines(zones)
    normals = [n for _, n in lines]
    rows = []
    slips = []
    previous_id = -1
    raw_rows = 0
    sentinel = np.iinfo(np.int64).max
    start = pd.Timestamp(validation_start or "2025-05-01T07:45:00Z").tz_convert("UTC")
    pilot_start = int(start.timestamp() * 1000)
    pilot_end = pilot_start + 3600_000
    if validation_hour:
        if start.strftime("%Y-%m-%d") != date or not date.startswith("2025-05-"):
            raise ValueError("Validation windows must be in the selected May raw partition")
    elif validation_start is not None or not "2025-01-01" <= date <= "2025-04-30":
        raise ValueError("Invalid validation/training partition selection")
    for block in complete_id_blocks(source):
        raw_rows += len(block)
        ids = block.object_id.to_numpy()
        if ids[0] <= previous_id or (np.diff(ids) < 0).any():
            raise ValueError("Raw ID order")
        previous_id = ids[-1]
        pt = block.loc[block.tracking_status.eq("TRACKING")]
        if validation_hour:
            active = pt.loc[
                pt.timestamp_ms.ge(pilot_start) & pt.timestamp_ms.lt(pilot_end),
                "object_id",
            ].unique()
            pt = pt.loc[pt.object_id.isin(active)]
        else:
            pt = pt.loc[pt.timestamp_ms.lt(END_MS)]
        if pt.empty:
            continue
        ids = pt.object_id.to_numpy()
        t = pt.timestamp_ms.to_numpy(dtype="int64")
        if not np.array_equal(t, pt.timestamp_ms.to_numpy()):
            raise ValueError("Invalid tracking times")
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(ids))]
        ends = np.r_[starts[1:], len(pt)]
        veh = pt.object_class.eq("vehicle").to_numpy()
        majority = np.add.reduceat(veh.astype("int64"), starts) * 2 > ends - starts
        lon, lat = pt.lon_deg.to_numpy(), pt.lat_deg.to_numpy()
        xy = (np.column_stack((lon, lat)) - ORIGIN) * METRES
        core = np.logical_and.reduce(
            [(xy[:, 0] - p[0]) * n[0] + (xy[:, 1] - p[1]) * n[1] > 0 for p, n in lines]
        )
        strip = contains(lon, lat, SLIP_STRIP)
        x, y = map_pixels(lon, lat)
        near = (x >= 315) & (x <= 485) & (y > 135) & (y < 275)
        check_slip = np.logical_or.reduceat(near, starts)
        first = np.empty((len(starts), 4), dtype=np.int64)
        incoming = np.full(len(pt), -1, dtype=np.int8)
        outgoing = incoming.copy()
        for a, name in enumerate(ARMS):
            hit = contains(lon, lat, zones[name + "_in"])
            first[:, a] = np.minimum.reduceat(np.where(hit, t, sentinel), starts)
            incoming[hit & (incoming < 0)] = a
            hit = contains(lon, lat, zones[name + "_out"])
            outgoing[hit & (outgoing < 0)] = a
        arms = first.argmin(axis=1)
        t0 = first[np.arange(len(arms)), arms]
        for i in np.flatnonzero(check_slip | (majority & (t0 < sentinel))):
            l, r = starts[i], ends[i]
            oid = int(ids[l])
            onset = int(t0[i])
            passes = (
                slip_passes(x[l:r], y[l:r], t[l:r], veh[l:r]) if check_slip[i] else []
            )
            for info in passes:
                if (
                    not validation_hour
                    or (info[1] < pilot_end and info[4] >= pilot_start)
                    or pilot_start <= onset < pilot_end
                ):
                    slips.append(
                        (
                            oid,
                            *info,
                            bool(majority[i]),
                            onset if onset < sentinel else None,
                        )
                    )
            if not majority[i] or onset == sentinel:
                continue
            if validation_hour and not pilot_start <= onset < pilot_end:
                continue
            arm = int(arms[i])
            lo = l + np.searchsorted(t[l:r], onset)
            if incoming[lo] != arm:
                raise ValueError("First touch mismatch")
            sl = slice(lo, r)
            label, dest, exit_ms = classify(
                t[sl],
                xy[sl],
                veh[sl],
                arm,
                incoming[sl],
                outgoing[sl],
                core[sl],
                strip[sl],
                normals,
                None,
            )
            for typ, s, a, b, e in passes:
                if s <= onset <= e:
                    label = (
                        "entry_on_confirmed_slip"
                        if typ == "three_gates"
                        else "entry_on_possible_slip"
                    )
                    dest = exit_ms = None
                    break
                if exit_ms is not None and onset <= e and exit_ms >= s:
                    label = (
                        "overlaps_confirmed_slip"
                        if typ == "three_gates"
                        else "possible_slip_overlap"
                    )
                    dest = exit_ms = None
                    break
            rows.append(
                (
                    oid,
                    onset,
                    ARMS[arm],
                    label,
                    dest,
                    exit_ms,
                    any(v[0] == "three_gates" for v in passes),
                )
            )
    entries = pd.DataFrame(rows, columns=ENTRY_FIELDS)
    entries["first_out_ms"] = entries.first_out_ms.astype("Int64")
    entries.to_csv(cache / f"{date}.csv.gz", index=False)
    slip = pd.DataFrame(slips, columns=SLIP_FIELDS)
    slip["first_in_ms"] = slip.first_in_ms.astype("Int64")
    slip.to_csv(cache / f"{date}_slip.csv", index=False)
    stats = dict(
        day=date,
        sha256=digest,
        raw_rows=raw_rows,
        entries=len(rows),
        slip_segments=len(slips),
    )
    tmp = cache / f"{date}.tmp"
    tmp.write_text(json.dumps(stats))
    tmp.replace(cache / f"{date}.json")
    return date, len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["repo", "raw", "cache"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--pilot-hour",
        action="store_true",
        help="Separate May 1 diagnostic only; no training outputs",
    )
    args = parser.parse_args()
    repo, raw, cache = map(Path.resolve, (args.repo, args.raw, args.cache))
    cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(
        (repo / "data/processed/sitpet_v1_1/raw_tracks_index.json").read_text()
    )
    if args.pilot_hour:
        day = "2025-05-01"
        m = next(v for v in manifest if v["date_utc"] == day)
        process_day(repo, raw, cache, day, m["sha256"], True)
        log = pd.read_csv(cache / (day + ".csv.gz"))
        log["origin_utc"] = pd.to_datetime(
            log.first_in_ms, unit="ms", utc=True
        ).dt.floor("15min")
        plan = json.loads(
            (repo / "group_b/pedestrian/pilot/window_inputs.json").read_text()
        )
        cells = log.groupby(["origin_utc", "in_arm"]).size()
        for origin, flow in zip(plan["origins"], plan["vehicles"]):
            for a, v in flow.items():
                if cells.get((pd.Timestamp(origin), a), 0) != v["actual"]:
                    raise ValueError("May 1 demand mismatch")
        categories = log.classification.value_counts().to_dict()
        (cache / "check.json").write_text(
            json.dumps(
                dict(
                    origins=plan["origins"],
                    B_entries=len(log),
                    reconciled_cells=16,
                    classification=categories,
                ),
                indent=2,
            )
        )
        print("Validation input audit", len(log), categories)
        sys.exit(0)
    remaining = {
        r["date_utc"]: r["sha256"]
        for r in manifest
        if "2025-01-01" <= r["date_utc"] <= "2025-04-30"
    }
    for d in list(remaining):
        flag = cache / f"{d}.json"
        if (
            flag.is_file()
            and json.loads(flag.read_text())["sha256"] == remaining[d]
            and (cache / f"{d}.csv.gz").is_file()
            and (cache / f"{d}_slip.csv").is_file()
        ):
            del remaining[d]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        while remaining or jobs:
            for d in list(remaining):
                if len(jobs) >= args.workers:
                    break
                if (raw / f"tracks_{d}.csv.gz").is_file():
                    f = pool.submit(process_day, repo, raw, cache, d, remaining.pop(d))
                    jobs[f] = d
            if jobs:
                done, _ = wait(jobs, timeout=8, return_when=FIRST_COMPLETED)
                for f in done:
                    day, entries = f.result()
                    del jobs[f]
                    print("processed", day, entries, flush=True)
            elif remaining:
                time.sleep(5)
