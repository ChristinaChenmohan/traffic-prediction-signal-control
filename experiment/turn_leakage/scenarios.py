"""Black-box boundary and perturbation checks on temporary six-month fixtures."""

from collections import Counter
from dataclasses import dataclass, replace
import gzip
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from experiment.turn_leakage.audit import (
    AVAILABLE, FEATURES, MONTHS, MOVEMENTS, ORIGIN, QUARTER, START, STOP,
    TURNS, formal_run, month_start, read_formal, utc,
)


@dataclass(frozen=True)
class Event:
    id: int
    first: int
    available: int | None
    arm: str
    turn: str
    repair: str = ""


def fixture(data, events, bad_quality=()):
    data.mkdir(parents=True)
    index = pd.date_range(pd.Timestamp(START, unit="ms", tz="UTC"),
                          pd.Timestamp(STOP, unit="ms", tz="UTC"), freq="15min", inclusive="left")
    actual = Counter((event.first // QUARTER * QUARTER, f"{event.arm}_{event.turn}")
                     for event in events if event.turn in TURNS)
    for month in MONTHS:
        select = index[index.month == int(month[-2:])]
        stamps = select.as_unit("ms").asi8
        seen = pd.DataFrame([[actual[t, move] for move in MOVEMENTS] for t in stamps],
                            index=select, columns=MOVEMENTS)
        good = ~np.isin(stamps, bad_quality)
        quality = seen.rename(columns=lambda name: f"{name}_observed")
        quality = quality.assign(occupied_cycle_proxy_ok=good, north_inlet_events=1)
        local = select.tz_convert("Europe/Vienna")
        calendar = pd.DataFrame({ORIGIN: select, "local_date": local.strftime("%Y-%m-%d"),
                                 "is_public_holiday": False})
        rows = [{
            "object_id": event.id, "entry_arm": event.arm, "turn": event.turn,
            "first_in_ms": event.first, AVAILABLE: event.available,
            "track_end_ms": event.available - 200 if event.available is not None else event.first,
            "repair_method": event.repair,
        } for event in events if pd.Timestamp(event.first, unit="ms", tz="UTC").month == select[0].month]
        ledger = pd.DataFrame(rows, columns=["object_id", "entry_arm", "turn", "first_in_ms",
                                            AVAILABLE, "track_end_ms", "repair_method"])
        with ZipFile(data / f"{month}.zip", "w", compression=ZIP_DEFLATED) as bundle:
            for name, frame in {
                "traffic_15min": seen.mask(pd.Series(~good, index=select), axis=0),
                "quality_15min": quality, "calendar": calendar, "vehicle_turns": ledger,
            }.items():
                frame = frame.rename_axis("entry_bin_utc")
                raw = frame.to_csv(index=name in {"traffic_15min", "quality_15min"}).encode("utf-8")
                bundle.writestr(f"{name}.csv.gz", gzip.compress(raw, mtime=0))


def scenario_events(t, may, june):
    return [
        Event(1, t - 1000, t + 1200, "north", "left"),  # 10:59:59, confirm 11:00:01.
        Event(2, t - 1_000, t, "east", "straight"),  # Exactly available at origin.
        Event(3, t - 4 * QUARTER, t - 500, "south", "right"),  # Inclusive oldest left edge.
        Event(4, t - QUARTER, t - 300, "west", "left"),  # Inclusive inner left edge.
        Event(5, t, t + 500, "north", "right"),  # At origin belongs to target.
        Event(6, t - 5000, None, "north", "unknown"),
        Event(7, t - 5000, t - 10, "north", "u_turn"),
        Event(8, t - 5000, t - 1, "west", "straight", "inferred_east_outlet"),
        Event(9, t - 4000, t + 500, "west", "right", "observed_after_short_gap"),
        Event(10, t - 4 * QUARTER - 1, t - 100, "south", "left"),  # Too old by one ms.
        Event(11, may - 1_000, may + 1, "east", "left"),  # Train label after cut.
        Event(12, june - 1_000, june, "south", "straight"),  # Label exactly at cut.
        Event(13, june - 2 * QUARTER + 1_000, june - QUARTER + 1_000, "west", "right"),
        Event(14, t - 2 * QUARTER - 1, t - 499, "east", "right"),  # Completion in later entry bucket.
    ]


def run_scenarios(formal_root, work):
    t = int(pd.Timestamp("2025-05-18 11:00", tz="UTC").timestamp()) * 1000
    midnight = t - 11 * 60 * 60_000
    may = int(pd.Timestamp("2025-05-01", tz="UTC").timestamp()) * 1000
    june = int(pd.Timestamp("2025-06-01", tz="UTC").timestamp()) * 1000
    baseline_events = scenario_events(t, may, june)
    # Keep a basic classified record in each ZIP so the formal CSV reader infers
    # integer timestamps even for months outside the synthetic test cases.
    anchors = [Event(100 + month, month_start(month) + 86_400_000,
                     month_start(month) + 86_401_000, "east", "left")
               for month in range(1, 7)]
    changed = [
        replace(event, turn="right") if event.id == 1 else
        replace(event, available=t + 1500, turn="left", repair="observed_after_isolated_jump")
        if event.id == 6 else
        replace(event, available=t + 900) if event.id == 9 else event
        for event in baseline_events
    ]
    changed.append(Event(15, t + 1000, t + 1600, "north", "left"))
    deleted = [event for event in baseline_events
               if event.available is None or not (event.available > t and event.first >= t - 4 * QUARTER)]
    # Include a true UTC cross-day history point without changing the 11:00 snapshot.
    night_event = Event(16, midnight - 600, midnight - 300, "south", "left")
    results = {}
    schema = {}
    for name, events, mask in (
        ("baseline", baseline_events, ()), ("future_retag_and_add", changed, ()),
        ("future_delete", deleted, ()),
        ("quality_flipped", baseline_events, (t, t + 7 * QUARTER)),
    ):
        data = work / f"data_{name}"
        fixture(data, [*events, *anchors, night_event], mask)
        folder = formal_run(formal_root, data, work / f"run_{name}")
        results[name] = read_formal(folder)
        if name == "baseline":
            schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))

    checks = []

    def check(name, observed, expected, category="boundary"):
        checks.append({"name": name, "category": category, "status": "pass" if observed == expected else "fail",
                       "observed": observed, "expected": expected})

    b = results["baseline"]
    x, y = b["validation"]
    current = x.loc[t]
    check("late 10:59:59 turn is absent at 11:00", int(current.past_15m_north_left), 0)
    check("available exactly at origin is included", int(current.past_15m_east_straight), 1)
    check("inclusive left boundary of oldest bucket", int(current.past_60m_south_right), 1)
    check("inclusive left boundary of final bucket", int(current.past_15m_west_left), 1)
    check("one millisecond too old is omitted", int(sum(current[col] for col in FEATURES if col.endswith("south_left"))), 0)
    check("event exactly at origin is target and not history", [
        int(current.past_15m_north_right), int(y.loc[t, "north_right"])], [0, 1])
    check("repair uses prior evidence and unknown/U-turn are excluded",
          {col: int(current[col]) for col in FEATURES if current[col]}, {
              "past_60m_south_right": 1, "past_45m_east_right": 1,
              "past_15m_east_straight": 1, "past_15m_west_left": 1, "past_15m_west_straight": 1,
          })
    check("late labels enter original bucket later", [
        int(x.loc[t + QUARTER, "past_30m_north_left"]),
        int(x.loc[t + QUARTER, "past_15m_north_left"]),
        int(x.loc[t + QUARTER, "past_30m_west_right"])], [1, 0, 1])
    check("known turn with completion in a later bucket keeps entry bucket",
          int(current.past_45m_east_right), 1)
    check("UTC midnight uses prior-day history", int(x.loc[midnight, "past_15m_south_left"]), 1)
    check("UTC May boundary assigns first window to validation and holds late train label", [
        may in x.index, may in b["train"][0].index, may - QUARTER in b["train"][0].index,
        int(x.loc[may, "past_15m_east_left"]), int(x.loc[may + QUARTER, "past_30m_east_left"]),
        schema["splits"]["train"]["purged_label_crossing_boundary"]], [True, False, False, 0, 1, 1])
    test = b["test"][0]
    check("UTC June boundary admits labels equal to cut and permits prior-month history", [
        june in test.index, june - QUARTER in x.index, int(test.loc[june, "past_15m_south_straight"]),
        int(test.loc[june, "past_30m_west_right"]), schema["splits"]["validation"]["purged_label_crossing_boundary"]],
          [True, True, 1, 1, 0])

    better = results["quality_flipped"]["validation"][0]
    check("same history, change only target quality, origin drops", [t in x.index, t in better.index], [True, False])
    check("missing observation inside four history buckets prevents retention", [
        t + 8 * QUARTER in x.index, t + 8 * QUARTER in better.index,
        t + 12 * QUARTER in better.index], [True, False, True])

    for name in ("future_retag_and_add", "future_delete"):
        variant = results[name]["validation"][0]
        delta = {field: [int(x.at[t, field]), int(variant.at[t, field])]
                 for field in FEATURES if x.at[t, field] != variant.at[t, field]}
        check(name + " leaves all 48 historical values unchanged at 11:00",
              delta, {}, "future_perturbation")
        check(name + " changes later history once evidence is available",
              any(variant.at[t + QUARTER, field] != x.at[t + QUARTER, field] for field in FEATURES),
              True, "sensitivity_control")

    return {"checks": checks, "passed": sum(test["status"] == "pass" for test in checks),
            "failed": sum(test["status"] == "fail" for test in checks),
            "future_perturbation_passed": sum(test["status"] == "pass"
                                              for test in checks if test["category"] == "future_perturbation"),
            "future_perturbation_total": sum(test["category"] == "future_perturbation" for test in checks),
            "origin_utc": utc(t)}

