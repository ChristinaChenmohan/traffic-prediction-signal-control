"""Classify daily vehicle trajectories and aggregate observed turn counts."""

from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd


ARMS = ("north", "east", "south", "west")  # Clockwise; names mean entry side.
TURNS = ("left", "straight", "right")
TURN_BY_OFFSET = ("u_turn", "left", "straight", "right")
COUNT_COLUMNS = [f"{arm}_{turn}" for arm in ARMS for turn in TURNS]
FIELDS = ["object_id", "timestamp_ms", "tracking_status", "object_class", "lon_deg", "lat_deg"]
ORIGIN = np.array([13.064, 47.8096])
METRES = np.array([111320 * math.cos(math.radians(ORIGIN[1])), 111320.0])
SLIP_STRIP = np.array(
    [
        [13.06414543354, 47.80995199031],
        [13.06404078857, 47.80991863155],
        [13.06396230541, 47.80990108059],
        [13.06396230205, 47.80985627190],
        [13.06404078383, 47.80985537222],
        [13.06414542867, 47.80988697378],
    ]
)
GATES = ((470, 150, 224), (390, 188, 260), (330, 208, 259))
LEDGER_COLUMNS = [
    "date_utc",
    "object_id",
    "entry_arm",
    "exit_arm",
    "turn",
    "status",
    "first_in_ms",
    "first_out_ms",
    "outlet_confirmed_at_ms",
    "track_start_ms",
    "track_end_ms",
    "movement_available_at_ms_assumed",
    "tracking_points",
    "vehicle_fraction",
    "entry_bin_utc",
    "entry_in_selected_day",
    "confirmed_slip_passages",
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(data)
    return digest.hexdigest()


def save_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def contains(x, y, polygon):
    """Even-odd containment, matching the existing project's polygon convention."""
    inside = np.zeros(len(x), dtype=bool)
    for (x1, y1), (x2, y2) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return inside


def core_lines(zones):
    shapes = [(zones["zebra_" + arm][:-1] - ORIGIN) * METRES for arm in ARMS]
    center = np.mean([shape.mean(axis=0) for shape in shapes], axis=0)
    lines = []
    for points in shapes:
        vectors = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(vectors, axis=1)
        candidates = []
        for j in np.argsort(lengths)[-2:]:
            normal = np.array([-vectors[j, 1], vectors[j, 0]]) / lengths[j]
            distance = float(np.dot(center - points[j], normal))
            candidates.append((abs(distance), points[j], np.sign(distance) * normal))
        _, point, normal = min(candidates, key=lambda value: value[0])
        lines.append((point, normal))
    return lines


def complete_id_blocks(path, chunksize=300_000):
    """Retain the final ID across chunks; reject unsorted input instead of splitting IDs."""
    tail = pd.DataFrame()
    previous = None
    for chunk in pd.read_csv(path, usecols=FIELDS, chunksize=chunksize):
        if chunk.object_id.isna().any() or not pd.api.types.is_integer_dtype(chunk.object_id):
            raise ValueError("Object IDs must be known integers")
        ids = chunk.object_id.to_numpy()
        if (np.diff(ids) < 0).any() or (previous is not None and ids[0] < previous):
            raise ValueError("Input must be sorted by object_id; sort externally before processing")
        previous = ids[-1]
        block = pd.concat([tail, chunk], ignore_index=True)
        split = int(np.searchsorted(block.object_id.to_numpy(), block.object_id.iloc[-1]))
        if split:
            yield block.iloc[:split]
        tail = block.iloc[split:].copy()
    if not tail.empty:
        yield tail


def map_pixels(lon, lat):
    # Existing project registration to the official 1063 x 750 road schematic.
    u, v = (lon - 13.0642) * 1e4, (lat - 47.8097) * 1e4
    return (
        76.4507990621947 * u - 0.005731688782779078 * v + 511.7309379142992,
        -0.03057287271603 * u - 113.81720586243418 * v + 436.79164361595815,
    )


def confirmed_slip_passes(x, y, ms, vehicle):
    """Conservative ordered three-gate evidence; not a census of bypass vehicles."""
    elapsed = np.diff(ms)
    continuous = (elapsed > 0) & (elapsed <= 1000) & (np.hypot(np.diff(x), np.diff(y)) < 120)
    gates = []
    for gx, low, high in GATES:
        ix = np.flatnonzero(continuous & (x[:-1] >= gx) & (x[1:] < gx)) + 1
        yhit = y[ix - 1] + (gx - x[ix - 1]) / (x[ix] - x[ix - 1]) * (y[ix] - y[ix - 1])
        gates.append(ix[(yhit >= low) & (yhit <= high)])
    passes = []
    for first in gates[0]:
        middle = gates[1][gates[1] > first]
        if not len(middle):
            continue
        last = gates[2][gates[2] > middle[0]]
        if not len(last):
            continue
        end = int(last[0])
        start = int(first) - 1
        if continuous[start:end].all() and vehicle[start : end + 1].mean() > 0.5:
            if not any(start <= right for _, _, right in passes):
                passes.append((int(ms[start]), int(ms[end]), end))
    return passes


def classify_track(ms, xy, vehicle, arm, incoming, outgoing, core, strip, normals):
    """Return (status, destination index, first outlet index, confirmation index).

    Requires a stable outlet, continuous trajectory, central-core passage and
    direction evidence. Unknown trajectories and U-turns never enter the 12 counts.
    """
    elapsed = np.diff(ms)
    jump = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    breaks = np.flatnonzero((elapsed > 1000) | (elapsed < 0) | (jump > 1.5 + 35 * elapsed / 1000))
    stop = int(np.searchsorted(ms, ms[0] + 240_000, side="right"))
    if len(breaks):
        stop = min(stop, int(breaks[0]) + 1)
    out = outgoing[:stop]
    candidates = np.flatnonzero((out[1:] >= 0) & (out[1:] == out[:-1]) & (np.diff(ms[:stop]) > 0))
    if not len(candidates):
        return "no_continuous_outlet", None, None, None
    first_out = int(candidates[0])
    confirmed = first_out + 1
    destination = int(out[first_out])
    if strip[: confirmed + 1].any():
        return "possible_slip_overlap", None, None, None
    if ((incoming[:confirmed] >= 0) & (incoming[:confirmed] != arm)).any():
        return "other_inlet_before_outlet", None, None, None
    inside = np.flatnonzero(core[1:first_out]) + 1
    if len(inside) < 2 or ms[inside[0]] == ms[inside[-1]]:
        return "no_main_core_evidence", None, None, None
    if (incoming[inside[0] + 1 : confirmed] == arm).any():
        return "returned_to_inlet", None, None, None
    inward = float(np.dot(xy[inside[0]] - xy[0], normals[arm]))
    outward = float(np.dot(xy[confirmed] - xy[inside[-1]], -normals[destination]))
    if min(inward, outward) < 1.0:
        return "unclear_orientation", None, None, None
    if vehicle[: confirmed + 1].mean() <= 0.5:
        return "pass_class_uncertain", None, None, None
    return TURN_BY_OFFSET[(destination - arm) % 4], destination, first_out, confirmed


def coverage_table(cycles, day):
    """Occupied-cycle proxy only: absence of tracks is not a detector outage log."""
    origin = pd.Timestamp(day, tz="UTC")
    start_ms = origin.value // 1_000_000
    rows = []
    for i in range(96):
        first, end = start_ms + i * 900_000, start_ms + (i + 1) * 900_000
        sample = cycles[(cycles >= first) & (cycles < end)]
        gap = int(np.diff(np.r_[first, sample, end]).max())
        rows.append(
            {
                "entry_bin_utc": (origin + pd.Timedelta(minutes=15 * i)).isoformat(),
                "observed_cycles": len(sample),
                "maximum_cycle_gap_ms": gap,
                "occupied_cycle_proxy_ok": bool(len(sample) and gap <= 1000),
            }
        )
    return pd.DataFrame(rows)


def aggregate(ledger, quality):
    entries = ledger.loc[ledger.entry_arm.isin(ARMS) & ledger.entry_in_selected_day].copy()
    classified = entries.loc[entries.turn.isin(TURNS)]
    values = classified.groupby(["entry_bin_utc", "entry_arm", "turn"]).size()
    wide = pd.DataFrame(0, index=quality.entry_bin_utc, columns=COUNT_COLUMNS, dtype="Int64")
    for (stamp, arm, turn), n in values.items():
        if stamp not in wide.index:
            raise ValueError("Entry timestamp outside selected UTC day")
        wide.loc[stamp, f"{arm}_{turn}"] = int(n)
    # Unknown movement counts are not redistributed or replaced with zero.
    audit = quality.set_index("entry_bin_utc").copy()
    for arm in ARMS:
        part = entries.loc[entries.entry_arm.eq(arm)]
        unresolved = part.loc[~part.turn.isin(TURNS) & ~part.status.eq("u_turn")]
        audit[f"{arm}_inlet_events"] = (
            part.groupby("entry_bin_utc").size().reindex(audit.index, fill_value=0)
        )
        audit[f"{arm}_unresolved"] = (
            unresolved.groupby("entry_bin_utc").size().reindex(audit.index, fill_value=0)
        )
        audit[f"{arm}_u_turn"] = (
            part.loc[part.status.eq("u_turn")]
            .groupby("entry_bin_utc")
            .size()
            .reindex(audit.index, fill_value=0)
        )
        decomposed = (
            wide[[f"{arm}_{turn}" for turn in TURNS]].sum(axis=1)
            + audit[f"{arm}_unresolved"]
            + audit[f"{arm}_u_turn"]
        )
        if not decomposed.equals(audit[f"{arm}_inlet_events"].astype("Int64")):
            raise ValueError(f"Turn/inlet reconciliation failed for {arm}")
    audit["unresolved_inlets"] = audit[[f"{a}_unresolved" for a in ARMS]].sum(axis=1)
    audit["u_turns"] = audit[[f"{a}_u_turn" for a in ARMS]].sum(axis=1)
    audit["classified_main_turns"] = wide.sum(axis=1)
    audit["all_main_inlet_events_classified"] = audit.unresolved_inlets.eq(0)
    # Even coverage-proxy-positive rows are observed counts, not complete ground truth.
    wide.loc[~audit.occupied_cycle_proxy_ok, :] = pd.NA
    return wide.rename_axis("entry_bin_utc"), audit


def reconcile_baseline(repo, ledger, day, output):
    source = repo / "reference_inlets.csv.gz"
    if not source.exists():
        result = {"status": "reference_unavailable", "reference_file": str(source)}
    else:
        columns = [f"{arm}_first_touch" for arm in ARMS]
        original = pd.read_csv(source, usecols=["origin_timestamp_utc"] + columns)
        original.index = pd.to_datetime(original.pop("origin_timestamp_utc"), utc=True)
        original = original.loc[original.index.strftime("%Y-%m-%d") == day]
        original.columns = ARMS
        if len(original) != 96:
            raise ValueError("Original four-direction reference does not contain 96 daily windows")
        new = (
            ledger.loc[ledger.entry_in_selected_day]
            .groupby(["entry_bin_utc", "entry_arm"])
            .size()
            .unstack(fill_value=0)
        )
        new.index = pd.to_datetime(new.index, utc=True)
        new = new.reindex(index=original.index, columns=original.columns, fill_value=0)
        difference = new - original
        result = {
            "status": "matched" if not difference.to_numpy().any() else "mismatch",
            "old_daily_total": int(original.to_numpy().sum()),
            "new_daily_total": int(new.to_numpy().sum()),
            "matching_cells": int((difference == 0).to_numpy().sum()),
            "total_cells": int(difference.size),
            "max_absolute_cell_difference": int(difference.abs().to_numpy().max()),
            "difference_by_arm": {arm: int(difference[arm].sum()) for arm in ARMS},
            "reference_file": str(source),
            "reference_sha256": sha256(source),
            "scope": "Whole-ID majority first inlet; classified + unresolved + u-turn; selected UTC day only",
        }
        if result["status"] != "matched":
            save_json(output / "baseline_reconciliation.json", result)
            raise ValueError("New inlet totals do not reconcile to the original four-direction source")
    save_json(output / "baseline_reconciliation.json", result)
    return result


def run(base, repo, output, day, chunksize=300_000, *, match_baseline=True, save_cycles=False):
    started = time.perf_counter()
    raw = base / f"tracks_{day}.csv.gz"
    geo = repo / "movement_relation_geofences.geojson"
    manifest = json.loads((repo / "raw_tracks_index.json").read_text(encoding="utf-8-sig"))
    expected = next(entry for entry in manifest if entry["date_utc"] == day)
    if raw.stat().st_size != expected["size_bytes"]:
        raise ValueError("Raw file size differs from the project source index")
    source_hash = sha256(raw)
    if source_hash != expected["sha256"]:
        raise ValueError("Raw file SHA256 differs from the project source index")
    features = json.loads(geo.read_text(encoding="utf-8-sig"))["features"]
    zones = {f["properties"]["name"]: np.asarray(f["geometry"]["coordinates"][0]) for f in features}
    for name in [f"{a}_{side}" for a in ARMS for side in ("in", "out")] + ["zebra_" + a for a in ARMS]:
        if name not in zones:
            raise ValueError(f"Missing geometry {name}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a new --output")
    output.mkdir(parents=True, exist_ok=True)
    lines = core_lines(zones)
    normals = [normal for _, normal in lines]
    records, slip_rows, cycles = [], [], []
    id_bounds = []
    diagnostics = Counter()
    sentinel = np.iinfo(np.int64).max
    day_start = pd.Timestamp(day, tz="UTC").value // 1_000_000
    day_end = day_start + 86_400_000
    for block in complete_id_blocks(raw, chunksize):
        diagnostics["raw_rows"] += len(block)
        diagnostics["raw_ids"] += block.object_id.nunique()
        id_bounds.append(
            block.groupby("object_id").timestamp_ms.agg(["min", "max", "size"]).reset_index()
        )
        raw_times = block.timestamp_ms.to_numpy(float)
        if not np.isfinite(raw_times).all() or not (raw_times == np.floor(raw_times)).all():
            raise ValueError("Invalid raw timestamps")
        in_day = (raw_times >= day_start) & (raw_times < day_end)
        diagnostics["raw_points_outside_named_utc_day"] += int((~in_day).sum())
        selected_times = raw_times if save_cycles else raw_times[in_day]
        cycles.append(np.unique(selected_times.astype(np.int64)))
        stable = block.loc[block.tracking_status.eq("TRACKING")].copy()
        diagnostics["ids_without_tracking_points"] += (
            block.object_id.nunique() - stable.object_id.nunique()
        )
        if stable.empty:
            continue
        ids = stable.object_id.to_numpy(np.int64)
        ms = stable.timestamp_ms.to_numpy(np.int64)
        lon, lat = stable.lon_deg.to_numpy(float), stable.lat_deg.to_numpy(float)
        good = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lon) <= 180) & (np.abs(lat) <= 90)
        vehicle = stable.object_class.eq("vehicle").to_numpy()
        starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
        ends = np.r_[starts[1:], len(stable)]
        majority = np.add.reduceat(vehicle.astype(np.int64), starts) * 2 > ends - starts
        xy = (np.column_stack((lon, lat)) - ORIGIN) * METRES
        core = (
            np.logical_and.reduce(
                [
                    (xy[:, 0] - point[0]) * normal[0] + (xy[:, 1] - point[1]) * normal[1] > 0
                    for point, normal in lines
                ]
            )
            & good
        )
        strip = contains(lon, lat, SLIP_STRIP) & good
        incoming = np.full(len(stable), -1, dtype=np.int8)
        outgoing = incoming.copy()
        first = np.full((len(starts), 4), sentinel, dtype=np.int64)
        for a, arm in enumerate(ARMS):
            hit = contains(lon, lat, zones[arm + "_in"]) & good
            first[:, a] = np.minimum.reduceat(np.where(hit, ms, sentinel), starts)
            incoming[hit & (incoming < 0)] = a
            hit = contains(lon, lat, zones[arm + "_out"]) & good
            outgoing[hit & (outgoing < 0)] = a
        px, py = map_pixels(lon, lat)
        near = (px >= 315) & (px <= 485) & (py > 135) & (py < 275) & good
        check_slip = np.logical_or.reduceat(near, starts)
        arms = first.argmin(axis=1)
        entry = first[np.arange(len(starts)), arms]
        for k, (lower, upper) in enumerate(zip(starts, ends)):
            if not majority[k]:
                diagnostics["non_vehicle_majority_ids"] += 1
                continue
            diagnostics["vehicle_majority_ids"] += 1
            oid = int(ids[lower])
            t = ms[lower:upper]
            if (np.diff(t) < 0).any():
                raise ValueError(f"Tracking times out of order for ID {oid}")
            passes = (
                confirmed_slip_passes(px[lower:upper], py[lower:upper], t, vehicle[lower:upper])
                if check_slip[k]
                else []
            )
            for first_gate, last_gate, _ in passes:
                slip_rows.append(
                    {
                        "date_utc": day,
                        "object_id": oid,
                        "first_gate_ms": first_gate,
                        "last_gate_ms": last_gate,
                        "has_observed_inlet": bool(entry[k] != sentinel),
                        "rule": "ordered_three_gates_vehicle_majority",
                    }
                )
            arm = int(arms[k])
            onset = int(entry[k])
            status, dest, exit_i, confirm_i = "no_observed_inlet", None, None, None
            first_out = confirmed_at = available = None
            if onset != sentinel:
                lo = lower + int(np.searchsorted(t, onset))
                if incoming[lo] != arm:
                    raise ValueError("Inlet reconstruction differs from observed first hit")
                if not good[lower:upper].all():
                    status = "invalid_coordinates"
                else:
                    status, dest, exit_i, confirm_i = classify_track(
                        ms[lo:upper],
                        xy[lo:upper],
                        vehicle[lo:upper],
                        arm,
                        incoming[lo:upper],
                        outgoing[lo:upper],
                        core[lo:upper],
                        strip[lo:upper],
                        normals,
                    )
                if confirm_i is not None:
                    first_out, confirmed_at = int(ms[lo + exit_i]), int(ms[lo + confirm_i])
                    if any(
                        onset <= last_gate and confirmed_at >= first_gate
                        for first_gate, last_gate, _ in passes
                    ):
                        status, dest, first_out, confirmed_at = (
                            "overlaps_confirmed_slip",
                            None,
                            None,
                            None,
                        )
                    else:
                        # Whole-ID majority is retrospective. Do not make it available at entry.
                        available = max(confirmed_at, int(t[-1])) + 200
            records.append(
                {
                    "date_utc": day,
                    "object_id": oid,
                    "entry_arm": ARMS[arm] if onset != sentinel else None,
                    "exit_arm": ARMS[dest] if dest is not None else None,
                    "turn": status if status in TURNS else None,
                    "status": status,
                    "first_in_ms": onset if onset != sentinel else None,
                    "first_out_ms": first_out,
                    "outlet_confirmed_at_ms": confirmed_at,
                    "track_start_ms": int(t[0]),
                    "track_end_ms": int(t[-1]),
                    "movement_available_at_ms_assumed": available,
                    "tracking_points": len(t),
                    "vehicle_fraction": float(vehicle[lower:upper].mean()),
                    "entry_bin_utc": (
                        pd.Timestamp(onset, unit="ms", tz="UTC").floor("15min").isoformat()
                        if onset != sentinel
                        else None
                    ),
                    "entry_in_selected_day": bool(day_start <= onset < day_end),
                    "confirmed_slip_passages": len(passes),
                }
            )
        print(f"{day}: {diagnostics['raw_rows']:,} rows; {len(records):,} vehicle IDs", flush=True)
    ledger = pd.DataFrame(records, columns=LEDGER_COLUMNS)
    pd.concat(id_bounds, ignore_index=True).to_csv(output / "all_id_bounds.csv.gz", index=False)
    for name in [
        "first_in_ms",
        "first_out_ms",
        "outlet_confirmed_at_ms",
        "track_start_ms",
        "track_end_ms",
        "movement_available_at_ms_assumed",
    ]:
        ledger[name] = pd.array(ledger[name], dtype="Int64")
    if ledger.object_id.duplicated().any():
        raise ValueError("A tracking ID was counted more than once")
    labelled = ledger.loc[ledger.turn.isin(TURNS) & ledger.entry_in_selected_day]
    if not (
        (labelled.outlet_confirmed_at_ms > labelled.first_out_ms)
        & (labelled.movement_available_at_ms_assumed >= labelled.track_end_ms + 200)
    ).all():
        raise ValueError("Invalid confirmation or class availability timestamp")
    all_cycles = np.unique(np.concatenate(cycles))
    quality = coverage_table(all_cycles, day)
    if save_cycles:
        deltas = np.diff(all_cycles)
        if not len(all_cycles) or (deltas < 0).any() or (deltas > np.iinfo(np.uint32).max).any():
            raise ValueError("Observation timestamps cannot be stored as lossless daily deltas")
        np.savez_compressed(
            output / "observation_cycles.npz",
            first_ms=np.array([all_cycles[0]], dtype=np.int64),
            deltas=deltas.astype(np.uint32),
        )
    counts, quality = aggregate(ledger, quality)
    ledger.to_csv(
        output / "vehicle_turns.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    counts.to_csv(output / "observed_turn_counts_15min.csv")
    quality.to_csv(output / "window_quality.csv")
    pd.DataFrame(
        slip_rows,
        columns=[
            "date_utc",
            "object_id",
            "first_gate_ms",
            "last_gate_ms",
            "has_observed_inlet",
            "rule",
        ],
    ).to_csv(output / "bypass_passages.csv", index=False)
    summary_rows = []
    for arm in ARMS:
        subset = ledger.loc[ledger.entry_arm.eq(arm) & ledger.entry_in_selected_day]
        n = int(subset.turn.isin(TURNS).sum())
        summary_rows.append(
            {
                "entry_arm": arm,
                "inlet_events": len(subset),
                **{turn: int(subset.turn.eq(turn).sum()) for turn in TURNS},
                "u_turn": int(subset.status.eq("u_turn").sum()),
                "unresolved": int((~subset.turn.isin(TURNS) & ~subset.status.eq("u_turn")).sum()),
                "classified_fraction": n / len(subset) if len(subset) else None,
            }
        )
    pd.DataFrame(summary_rows).to_csv(output / "direction_summary.csv", index=False)
    reconciliation = (
        reconcile_baseline(repo, ledger, day, output)
        if match_baseline
        else {"status": "deferred_to_global_entry_time_aggregation"}
    )
    diagnostics.update(
        {
            "inlet_events": int((ledger.entry_arm.notna() & ledger.entry_in_selected_day).sum()),
            "classified_main_LSR": len(labelled),
            "inlet_events_outside_named_utc_day": int(
                (ledger.entry_arm.notna() & ~ledger.entry_in_selected_day).sum()
            ),
            "vehicle_ids_without_inlet": int(ledger.entry_arm.isna().sum()),
            "confirmed_bypass_passages": len(slip_rows),
            "coverage_proxy_ok_windows": int(quality.occupied_cycle_proxy_ok.sum()),
            "total_windows": 96,
        }
    )
    report = {
        "day_utc": day,
        "status": "daily_stage_no_model_training",
        "diagnostics": dict(diagnostics),
        "cycles_first_ms": int(all_cycles[0]),
        "cycles_last_ms": int(all_cycles[-1]),
        "baseline_reconciliation": reconciliation,
        "classification_counts": ledger.status.value_counts().to_dict(),
        "source": {
            "path": str(raw),
            "bytes": raw.stat().st_size,
            "sha256": source_hash,
            "matches_project_source_index": True,
        },
        "geometry": {"path": str(geo), "sha256": sha256(geo)},
        "code_sha256": sha256(Path(__file__)),
        "seconds": round(time.perf_counter() - started, 3),
        "protocol": {
            "entry_sides": list(ARMS),
            "count_columns": COUNT_COLUMNS,
            "bin_minutes": 15,
            "maximum_continuity_gap_ms": 1000,
            "maximum_travel_seconds": 240,
            "stable_outlet_points": 2,
            "minimum_core_points": 2,
            "vehicle_class": "strict majority of TRACKING points over the whole ID",
            "availability": "max(track end, second stable outlet point) + assumed 200 ms; archive approximation",
            "unknown_policy": "do not redistribute; report separately",
            "missing_window_policy": "NA in counts where occupied-cycle proxy fails",
            "bypass_policy": "three-gate passages reported separately, not assigned to main-junction right turns",
            "day_boundary_policy": "retain full tracks within source, including cross-midnight points; aggregate only entries inside selected UTC day; no external cross-file stitching",
        },
        "limitations": [
            "Observed classified traffic is not complete traffic ground truth.",
            "Occupied cycles are not a detector heartbeat or uptime log.",
            "Three-gate bypass counts are conservative evidence, not complete bypass flow.",
            "No X/y or online features are built in this pilot.",
            "No traffic-light phases or permission rules are inferred from trajectories.",
        ],
    }
    save_json(output / "audit_summary.json", report)
    print(json.dumps(report["diagnostics"], indent=2), flush=True)
    print(f"OUTPUT={output}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, required=True, help="Folder containing tracks_YYYY-MM-DD.csv.gz"
    )
    parser.add_argument(
        "--reference", type=Path, default=Path(__file__).resolve().parents[1] / "raw_reference"
    )
    parser.add_argument("--day", default="2025-01-01")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunksize", type=int, default=300_000)
    args = parser.parse_args()
    base = args.raw.resolve()
    repo = args.reference.resolve()
    output = args.output.resolve()
    if args.chunksize < 1:
        parser.error("--chunksize must be positive")
    pd.Timestamp(args.day, tz="UTC")
    run(base, repo, output, args.day, args.chunksize, match_baseline=False)


if __name__ == "__main__":
    main()
