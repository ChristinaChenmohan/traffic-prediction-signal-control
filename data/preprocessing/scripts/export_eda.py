"""Export chart-ready tables from the six published monthly bundles."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from review_turn_repairs import METHODS
from traffic_day import ARMS, COUNT_COLUMNS, TURNS


DATA = Path(__file__).resolve().parents[2]
STAMP = "entry_bin_utc"
TZ = "Europe/Vienna"
EVENTS = ["inlet_events", "classified_after", "classified_before", "unresolved_after",
          "unresolved_before", "u_turn", "approved_repairs",
          *(f"{turn}_observed" for turn in TURNS)]


def read_csv(bundle, name, **kwargs):
    with bundle.open(f"{name}.csv.gz") as stream:
        return pd.read_csv(stream, compression="gzip", **kwargs)


def time_index(frame, key, expected):
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop(key), utc=True), name=STAMP)
    if not frame.index.equals(expected):
        raise ValueError(f"{key}: missing, duplicate, or out-of-order windows")
    return frame


def rate(numerator, denominator):
    return numerator.mul(100).div(denominator.where(denominator.ne(0)))


def read_month(path):
    start = pd.Timestamp(path.stem + "-01", tz="UTC")
    stop = start + pd.offsets.MonthBegin()
    expected = pd.date_range(start, stop, freq="15min", inclusive="left", name=STAMP)
    pedestrian_names = [f"{arm}_pedestrian_crosswalk_entries" for arm in ARMS]
    with ZipFile(path) as bundle:
        flow = time_index(read_csv(bundle, "traffic_15min", dtype=dict.fromkeys(COUNT_COLUMNS, "Int64")), STAMP, expected)
        quality = time_index(read_csv(bundle, "quality_15min"), STAMP, expected)
        people = time_index(read_csv(bundle, "pedestrian_crosswalks_15min", dtype=dict.fromkeys(pedestrian_names, "Int64")),
                            "interval_start_utc", expected)
        calendar = time_index(read_csv(bundle, "calendar"), "origin_timestamp_utc", expected)
        repairs = read_csv(bundle, "approved_turn_repairs",
                           usecols=["object_id", "first_in_ms", "entry_arm", "turn", "repair_method"])
    vehicle_ok = quality.occupied_cycle_proxy_ok
    if not (~vehicle_ok).equals(quality.counts_missing):
        raise ValueError(f"{path.name}: inconsistent vehicle window flags")
    if not repairs.entry_arm.isin(ARMS).all() or not repairs.turn.isin(TURNS).all():
        raise ValueError(f"{path.name}: unexpected repair arm or turn")
    if repairs.object_id.duplicated().any() or not repairs.repair_method.isin(METHODS).all():
        raise ValueError(f"{path.name}: duplicate ID or unexpected repair method")

    repairs[STAMP] = pd.to_datetime(repairs.first_in_ms, unit="ms", utc=True).dt.floor("15min")
    if not repairs[STAMP].isin(expected).all():
        raise ValueError(f"{path.name}: repair is outside its UTC month")
    for method in METHODS:
        counts = repairs.loc[repairs.repair_method.eq(method)].groupby(STAMP).size()
        if not counts.reindex(expected, fill_value=0).equals(quality[method]):
            raise ValueError(f"{path.name}: repair record counts disagree for {method}")

    local = expected.tz_convert(TZ)
    common = pd.DataFrame({
        "timestamp_local": local.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "month_utc": path.stem,
        "date_local": local.strftime("%Y-%m-%d"),
        "hour_local": local.hour,
        "minute_local": local.minute,
        "weekday_local": local.dayofweek,
        "is_weekend_local": local.dayofweek >= 5,
        "is_public_holiday": calendar.is_public_holiday,
        "vehicle_coverage_ok": vehicle_ok,
        "pedestrian_coverage_complete": people.pedestrian_coverage_complete,
        "observed_cycles": quality.observed_cycles,
        "maximum_cycle_gap_ms": quality.maximum_cycle_gap_ms,
    }, index=expected)
    if not common.date_local.equals(calendar.local_date):
        raise ValueError(f"{path.name}: local calendar disagrees with timezone conversion")
    people_ok = people.pedestrian_coverage_complete
    if not people_ok.equals(people[pedestrian_names].notna().all(axis=1)):
        raise ValueError(f"{path.name}: inconsistent pedestrian window flags")

    windows = []
    for arm in ARMS:
        rows = common.assign(approach=arm)
        for turn in TURNS:
            movement = f"{arm}_{turn}"
            rows[turn] = flow[movement]
            rows[f"{turn}_observed"] = quality[f"{movement}_observed"]
            if not rows[turn].equals(rows[f"{turn}_observed"].astype("Int64").where(vehicle_ok)):
                raise ValueError(f"{path.name}: counts disagree for {movement}")
        rows["inlet_events"] = quality[f"{arm}_inlet_events"]
        rows["unresolved_after"] = quality[f"{arm}_unresolved"]
        rows["u_turn"] = quality[f"{arm}_u_turn"]
        rows["classified_after"] = rows[[f"{turn}_observed" for turn in TURNS]].sum(axis=1)
        assigned = rows.classified_after + rows.unresolved_after + rows.u_turn
        if not assigned.equals(rows.inlet_events):
            raise ValueError(f"{path.name}: inconsistent inlet counts for {arm}")
        arm_repairs = repairs.loc[repairs.entry_arm.eq(arm)]
        counts = arm_repairs.groupby(STAMP).size()
        rows["approved_repairs"] = counts.reindex(expected, fill_value=0)
        rows["classified_before"] = rows.classified_after - rows.approved_repairs
        rows["unresolved_before"] = rows.unresolved_after + rows.approved_repairs
        rows["classification_coverage_pct"] = rate(rows.classified_after, rows.inlet_events)
        rows["pedestrian_crosswalk_entries"] = people[f"{arm}_pedestrian_crosswalk_entries"]
        if rows.classified_before.lt(0).any():
            raise ValueError(f"{path.name}: repairs exceed classified vehicles for {arm}")
        windows.append(rows.reset_index())

    repairs["month_utc"] = path.stem
    repair_counts = repairs.groupby(["month_utc", "entry_arm", "repair_method", "turn"]).size()
    availability = {
        "month_utc": path.stem,
        "expected_windows": len(expected),
        "vehicle_coverage_ok_windows": int(vehicle_ok.sum()),
        "vehicle_missing_windows": int((~vehicle_ok).sum()),
        "pedestrian_coverage_complete_windows": int(people_ok.sum()),
        "both_coverage_ok_windows": int((vehicle_ok & people_ok).sum()),
    }
    return pd.concat(windows, ignore_index=True), repair_counts.rename("approved_repairs").reset_index(), availability


def export(source, output):
    paths = [source / f"2025-{month:02}.zip" for month in range(1, 7)]
    windows, repairs, availability = zip(*(read_month(path) for path in paths))
    windows = pd.concat(windows, ignore_index=True).sort_values([STAMP, "approach"])
    repairs = pd.concat(repairs, ignore_index=True)
    availability = pd.DataFrame(availability)
    total_windows = availability.drop(columns="month_utc").sum().to_dict()
    availability.loc[len(availability)] = {"month_utc": "all", **total_windows}
    for key in ("vehicle_coverage_ok", "pedestrian_coverage_complete", "both_coverage_ok"):
        availability[f"{key}_pct"] = rate(availability[f"{key}_windows"], availability.expected_windows)

    monthly = windows.groupby(["month_utc", "approach"], as_index=False)[EVENTS].sum()
    months = monthly.groupby("month_utc", as_index=False)[EVENTS].sum().assign(approach="all")
    approaches = monthly.groupby("approach", as_index=False)[EVENTS].sum().assign(month_utc="all")
    total = pd.DataFrame([monthly[EVENTS].sum()]).assign(month_utc="all", approach="all")
    coverage = pd.concat([monthly, months, approaches, total], ignore_index=True)
    coverage["coverage_before_pct"] = rate(coverage.classified_before, coverage.inlet_events)
    coverage["coverage_after_pct"] = rate(coverage.classified_after, coverage.inlet_events)
    coverage["coverage_gain_pp"] = coverage.coverage_after_pct - coverage.coverage_before_pct

    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("traffic_by_approach_15min", windows),
        ("coverage_monthly", coverage),
        ("repairs_monthly", repairs),
        ("window_availability_monthly", availability),
    ):
        frame.to_csv(output / f"{name}.csv", index=False, float_format="%.8f", lineterminator="\n")
    print(f"Exported {len(windows):,} approach windows and {int(repairs.approved_repairs.sum()):,} repairs to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "model_data")
    parser.add_argument("--output", type=Path, default=DATA / "eda")
    args = parser.parse_args()
    export(args.data, args.output)


if __name__ == "__main__":
    main()
