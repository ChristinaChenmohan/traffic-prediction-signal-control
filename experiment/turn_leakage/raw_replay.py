"""Selected real-track replays with and without archived track closure information."""

from collections import Counter
from contextlib import redirect_stdout
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiment.turn_leakage.audit import AVAILABLE, FEATURES, QUARTER, TURNS, file_sha, utc

REPLAY_DAYS = {"train": "2025-03-15", "validation": "2025-05-17", "test": "2025-06-14"}


def replay_origins(ledger, candidates):
    scored = []
    for t in candidates:
        hour = (int(t) % 86_400_000) // 3_600_000
        if not 8 <= hour < 19:
            continue
        window = ledger[ledger.first_in_ms.ge(t - 4 * QUARTER) & ledger.first_in_ms.lt(t)]
        open_with_outlet = window.outlet_confirmed_at_ms.le(t - 200) & window.track_end_ms.gt(t - 200)
        repairs = window.loc[window.repair_method.notna() & window[AVAILABLE].le(t), "repair_method"]
        scored.append((int(t), int(open_with_outlet.sum()), repairs.nunique(), len(repairs)))
    if not scored:
        return []
    first = max(scored, key=lambda item: (item[1], item[2], item[3], -item[0]))
    remaining = [item for item in scored if abs(item[0] - first[0]) >= 4 * QUARTER]
    second = max(remaining, key=lambda item: (item[2], item[1], item[3], -item[0]), default=None)
    return sorted([first[0]] + ([second[0]] if second else []))


def read_points(path, ids, columns):
    matching = []
    for batch in pd.read_csv(path, usecols=columns, chunksize=500_000,
                             dtype={"object_class": "category", "tracking_status": "category"}):
        hit = batch[batch.object_id.isin(ids)]
        if not hit.empty:
            matching.append(hit)
    if not matching:
        return pd.DataFrame(columns=columns)
    return pd.concat(matching, ignore_index=True).sort_values("object_id", kind="stable")


def replay_repairs(ledger, points, reviewer, context):
    rules, _, _ = context
    possible = ledger[ledger.status.eq("no_continuous_outlet") & ledger.entry_arm.isin(("north", "west"))]
    stable = points[points.tracking_status.eq("TRACKING") & points.object_id.isin(possible.object_id)]
    groups = dict(tuple(stable.groupby("object_id", sort=False)))
    for entry in possible.itertuples(index=False):
        track = groups[entry.object_id]
        after = track[track.timestamp_ms.ge(entry.first_in_ms)].sort_values("timestamp_ms", kind="stable")
        gaps = np.diff(after.timestamp_ms.to_numpy())
        xy = (after[["lon_deg", "lat_deg"]].to_numpy() - rules.ORIGIN) * rules.METRES
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        breaks = np.flatnonzero((gaps > 1000) | (gaps < 0) | (steps > 1.5 + 35 * gaps / 1000))
        if not len(breaks):
            stop = "track_ended_without_confirmed_outlet"
            destinations = (None,)
        elif entry.entry_arm == "north":
            stop = "gap_over_1s" if gaps[breaks[0]] > 1000 else "position_jump"
            destinations = ("east", "south", "west")
        else:
            continue
        for destination in destinations:
            candidate = SimpleNamespace(source_day_utc=entry.date_utc, entry_arm=entry.entry_arm,
                                        first_in_ms=entry.first_in_ms, tracking_points=len(track),
                                        stop_reason=stop, later_outlet=destination)
            patch = reviewer.classify(entry.object_id, candidate, track, *context)
            if patch is not None:
                yield patch
                break


def calculate(points, day, work, geometry, rules, reviewer, context):
    """Use the production raw classifiers, with candidate evidence derived only from supplied points."""
    source = work / "input"
    source.mkdir(parents=True)
    path = source / f"tracks_{day}.csv.gz"
    points.to_csv(path, index=False)
    manifest = [{"date_utc": day, "size_bytes": path.stat().st_size, "sha256": file_sha(path)}]
    (source / "raw_tracks_index.json").write_text(json.dumps(manifest), encoding="utf-8")
    (source / "movement_relation_geofences.geojson").write_bytes(geometry.read_bytes())
    output = work / "output"
    with (work / "classifier.log").open("w", encoding="utf-8") as log, redirect_stdout(log):
        rules.run(source, source, output, day, match_baseline=False)
    ledger = pd.read_csv(output / "vehicle_turns.csv.gz", dtype={AVAILABLE: "Int64", "first_in_ms": "Int64"})
    ledger["repair_method"] = ""
    ledger = ledger.set_index("object_id", drop=False)
    for patch in replay_repairs(ledger, points, reviewer, context):
        oid = patch["object_id"]
        for col in ("turn", "repair_method", AVAILABLE):
            ledger.loc[oid, col] = patch[col]
    return ledger


def event_signatures(ledger):
    return {
        int(row.object_id): (str(row.entry_arm), str(row.turn), int(row.first_in_ms), int(getattr(row, AVAILABLE)))
        for row in ledger.loc[ledger.turn.isin(TURNS)].itertuples(index=False)
    }


def visible(events, t):
    return {oid: value for oid, value in events.items()
            if t - 4 * QUARTER <= value[2] < t and value[3] <= t}


def cells(events, t):
    totals = Counter()
    for arm, turn, first, _ in events.values():
        lag = (t // QUARTER - first // QUARTER) * 15
        totals[f"past_{lag}m_{arm}_{turn}"] += 1
    return totals


def compare_cells(actual, expected, t):
    seen, target = cells(actual, t), cells(expected, t)
    return [{"field": col, "actual": seen[col], "expected": target[col]}
            for col in FEATURES if seen[col] != target[col]]


def details(actual, expected, original, raw, t):
    lookup = raw.set_index("object_id")
    cases = []
    for oid in sorted(set(actual) | set(expected)):
        if actual.get(oid) == expected.get(oid):
            continue
        full = original.get(oid)
        raw_row = lookup.loc[oid] if oid in lookup.index else None
        cases.append({
            "object_id": oid, "origin_utc": utc(t), "prefix_visible": actual.get(oid),
            "archive_visible": expected.get(oid), "archive_turn": full,
            "archive_track_end_ms": int(raw_row.track_end_ms) if raw_row is not None else None,
            "archive_outlet_confirmation_ms": int(raw_row.outlet_confirmed_at_ms)
            if raw_row is not None and pd.notna(raw_row.outlet_confirmed_at_ms) else None,
        })
    return cases


def run_raw_replay(events, tables, raw_dirs, root, work):
    if not raw_dirs:
        return {"status": "skipped", "reason": "no --raw-dir supplied", "partitions": [], "origins": 0}
    scripts = root / "data/preprocessing/scripts"
    reference = root / "data/preprocessing/raw_reference"
    geometry = reference / "movement_relation_geofences.geojson"
    manifest = {item["name"]: item for item in json.loads(
        (reference / "raw_tracks_index.json").read_text(encoding="utf-8-sig"))}
    sys.path.insert(0, str(scripts))
    try:
        rules = importlib.import_module("traffic_day")
        reviewer = importlib.import_module("review_turn_repairs")
    finally:
        sys.path.pop(0)
    context = reviewer.context(reference)
    result = {"partitions": [], "origins": 0, "feature_values": 0, "prefix_failures": 0,
              "prefix_cell_mismatches": 0, "prefix_id_mismatches": 0,
              "full_archive_publication_id_mismatches": 0, "closed_control_id_mismatches": 0,
              "raw_source_failures": 0, "origin_details": [],
              "raw_classifier_sha256": {Path(mod.__file__).name: file_sha(Path(mod.__file__))
                                        for mod in (rules, reviewer)},
              "geometry_sha256": file_sha(geometry)}
    for split, day in REPLAY_DAYS.items():
        name = f"tracks_{day}.csv.gz"
        entry = manifest[name]
        paths = [Path(d).resolve() / name for d in raw_dirs]
        existing = [p for p in paths if p.is_file()]
        source = next((p for p in existing
                       if p.stat().st_size == entry["size_bytes"] and file_sha(p) == entry["sha256"]), None)
        if source is None:
            result["partitions"].append({"date_utc": day, "split": split,
                                         "status": "fail" if existing else "skipped",
                                         "reason": "size or SHA-256 mismatch" if existing else "partition absent"})
            result["raw_source_failures"] += bool(existing)
            continue
        midnight = int(pd.Timestamp(day, tz="UTC").timestamp()) * 1000
        x = tables[split][0]
        day_ledger = events[events.source_day_utc.eq(day)]
        origins = replay_origins(day_ledger, [t for t in x.index if midnight <= t < midnight + 86_400_000])
        if not origins:
            result["partitions"].append({"date_utc": day, "split": split, "status": "skipped",
                                         "reason": "no retained origin in the daytime sampling range"})
            continue
        selection = pd.Series(False, index=day_ledger.index)
        for t in origins:
            selection |= day_ledger.first_in_ms.ge(t - 4 * QUARTER) & day_ledger.first_in_ms.lt(t)
        published = day_ledger[selection]
        ids = set(published.object_id)
        data = read_points(source, ids, rules.FIELDS)
        found = set(data.object_id)
        part = {"date_utc": day, "split": split, "status": "verified", "sha256": entry["sha256"],
                "raw_rows_used": len(data), "published_ids_selected": len(ids),
                "raw_ids_found": len(found), "missing_ids": sorted(int(i) for i in ids - found),
                "repair_methods": {str(k): int(v)
                                   for k, v in published.repair_method.value_counts().items() if v}}
        result["partitions"].append(part)
        if ids - found or data.empty:
            part["status"] = "fail"
            result["raw_source_failures"] += 1
        if data.empty:
            continue
        day_work = work / day
        whole = calculate(data, day, day_work / "full", geometry, rules, reviewer, context)
        archive, shipping = event_signatures(whole), event_signatures(published)
        archive_delta = sorted(oid for oid in set(archive) | set(shipping) if archive.get(oid) != shipping.get(oid))
        part["full_archive_publication_id_mismatches"] = len(archive_delta)
        part["full_archive_publication_examples"] = [
            {"object_id": oid, "raw_rebuilt": archive.get(oid), "published": shipping.get(oid)}
            for oid in archive_delta[:12]]
        result["full_archive_publication_id_mismatches"] += len(archive_delta)
        for t in origins:
            cutoff = t - 200  # Simulated point receipt. No true detector delivery or ID-end messages.
            prefix = data[data.timestamp_ms.le(cutoff)]
            case_work = day_work / str(t)
            reconstructed = calculate(prefix, day, case_work, geometry, rules, reviewer, context)
            actual = visible(event_signatures(reconstructed), t)
            expected = visible(archive, t)
            real_expected = visible(shipping, t)
            comparisons = compare_cells(actual, expected, t)
            shipping_values = compare_cells(expected, real_expected, t)
            attr = details(actual, expected, archive, published, t)
            # Membership in the control is deliberately determined using hindsight.
            # It establishes how the classifier behaves when all TRACKING points are already present.
            hour_ids = set(published.loc[published.first_in_ms.ge(t - 4 * QUARTER)
                                         & published.first_in_ms.lt(t), "object_id"])
            closed = hour_ids & set(data.loc[data.tracking_status.eq("TRACKING")]
                                    .groupby("object_id").timestamp_ms.max().loc[lambda last: last.le(cutoff)].index)
            closed_mismatch = len([c for c in attr if c["object_id"] in closed])
            part_features = x.loc[t, list(FEATURES)]
            published_cells = cells(real_expected, t)
            # For these daytime samples the ledger selected by source day should cover all
            # counted vehicles. A difference is preserved if source-day filtering omits any.
            production_delta = [
                {"field": col, "formal": int(part_features[col]), "selected_ledger": published_cells[col]}
                for col in FEATURES if part_features[col] != published_cells[col]
            ]
            entry = {
                "origin_utc": utc(t), "cutoff_utc": utc(cutoff), "prefix_raw_rows": len(prefix),
                "archive_visible": len(expected), "prefix_visible": len(actual),
                "prefix_feature_value_mismatches": len(comparisons),
                "archive_vs_published_feature_value_mismatches": len(shipping_values),
                "selected_published_vs_production_feature_value_mismatches": len(production_delta),
                "closed_control_ids": len(closed), "closed_control_mismatches": closed_mismatch,
                "prefix_object_id_mismatches": len(attr), "feature_examples": comparisons,
                "object_examples": attr[:8], "published_comparison": shipping_values,
                "formal_comparison": production_delta,
            }
            (case_work / "comparisons.json").write_text(
                json.dumps({"summary": entry, "all_object_differences": attr}, indent=2), encoding="utf-8")
            result["origin_details"].append(entry)
            result["origins"] += 1
            result["feature_values"] += len(FEATURES)
            result["prefix_failures"] += bool(attr or comparisons or shipping_values or production_delta)
            result["prefix_cell_mismatches"] += len(comparisons)
            result["prefix_id_mismatches"] += len(attr)
            result["closed_control_id_mismatches"] += closed_mismatch
        print(f"Raw replay {day}: {len(origins)} origins, {len(found)} source IDs", flush=True)
    result["status"] = (
        "fail" if any(result[key] for key in ("prefix_failures", "raw_source_failures",
                                               "full_archive_publication_id_mismatches"))
        else "pass" if result["origins"] else "skipped"
    )
    return result

