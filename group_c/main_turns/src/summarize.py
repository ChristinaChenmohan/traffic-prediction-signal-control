"""Summarize paired runs by hour, period and junction arm; validate the archived demand."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


SCOPES = {
    "all": ["peak", "regular", "high_ped"],
    "original_8": ["peak", "regular"],
    "peak": ["peak"],
    "regular": ["regular"],
    "high_ped": ["high_ped"],
}
MODES = ["fixed", "rf", "xgb"]
KEY = ["hour_utc", "seed"]
DRAWS = 20000


def bootstrap(matrix, groups):
    # The same ten seed labels are reused across all hours, so resample their columns jointly.
    rng = np.random.default_rng(20251122)
    n, s = matrix.shape
    si = rng.integers(s, size=(DRAWS, s))
    conditional = matrix.mean(axis=0)[si].mean(axis=1)
    hi = np.concatenate(
        [
            rng.choice(idx, (DRAWS, len(idx)), replace=True)
            for g in sorted(set(groups))
            if len(idx := np.flatnonzero(groups == g))
        ],
        axis=1,
    )
    crossed = matrix[hi[:, :, None], si[:, None, :]].mean(axis=(1, 2))
    return [
        *np.quantile(conditional, [0.025, 0.975]),
        *np.quantile(crossed, [0.025, 0.975]),
    ]


def summarize(out):
    r = pd.read_csv(out / "runs.csv")
    d = pd.read_csv(out / "directions.csv")
    p = pd.read_csv(out / "plans.csv")
    manifest = pd.read_csv(out / "pairs.csv")
    turns = pd.read_csv(out / "turns.csv")
    audit = pd.read_csv(out / "input_audit.csv")
    if (
        r.duplicated(KEY + ["mode"]).any()
        or set(r["mode"]) != set(MODES)
        or len(r) != 360
    ):
        raise ValueError("Incomplete or repeated simulations")
    blocks = r.groupby(KEY)
    if not (
        (blocks.size() == 3).all()
        and (
            blocks[
                [
                    "vehicles_sha256",
                    "people_sha256",
                    "cars",
                    "persons",
                    "excluded_confirmed_slip",
                ]
            ].nunique()
            == 1
        )
        .all()
        .all()
    ):
        raise ValueError("Unpaired demand")
    if (
        set(r.seed) != set(range(42, 52))
        or not (r.groupby(["hour_utc", "mode"]).size() == 10).all()
    ):
        raise ValueError("Incomplete seed grid")
    if (
        len(d) != 1440
        or len(turns) != 192
        or len(audit) != 192
        or len(p) != 144
        or len(manifest) != 120
    ):
        raise ValueError("Unexpected output coverage")
    if not (r.checked_seconds.eq(3600).all() and r.scheduled_slip_vehicles.eq(0).all()):
        raise ValueError("Wrong horizon or active bypass")
    if not (r.ew_simultaneous_release_seconds.eq(0).all() and r.pedestrian_signal_mismatch_seconds.eq(0).all()):
        raise ValueError("Recorded signals violate the west/east separation or the pedestrian window")
    if not ((p.east_green_s + p.west_green_s == p.ew_green_s)
            & (p.ew_green_s + p.ew_switch_s == p.ew_budget_s)
            & (p.ew_budget_s + p.ns_green_s == 62)).all():
        raise ValueError("The protected green times do not reconcile to the cycle budget")
    if not (
        d.groupby(KEY + ["mode"])[["car_wait_total_s", "pedestrian_wait_total_s"]]
        .sum()
        .to_numpy()
        == r.sort_values(KEY + ["mode"])[
            ["car_wait_total_s", "ped_wait_total_s"]
        ].to_numpy()
    ).all():
        raise ValueError("Arm wait totals do not reconcile")
    flag = pd.read_csv(out / "flags.csv")
    nflag = {
        k: int((flag.check == k).sum())
        for k in [
            "red_car_entries",
            "red_ped_entries",
            "occupied_crossing_with_conflicting_release",
            "car_body_on_occupied_crossing",
            "collision",
        ]
    }
    for raw, field in zip(
        nflag,
        [
            "car_red",
            "ped_red",
            "occupied_conflicts",
            "body_overlap_samples",
            "collisions",
        ],
    ):
        if nflag[raw] != r[field].sum():
            raise ValueError(f"Unreconciled {raw}")
    mapping = dict(zip(audit.hour_utc, audit.group))
    for name in ["vehicles", "people"]:
        unique = r.groupby("hour_utc")[name + "_sha256"].nunique()
        if not unique.eq(10).all():
            raise ValueError("Identical random demand for distinct seeds")
    cols = ["hour_utc", "origin_utc", "arm"]
    turn = turns.merge(audit, on=cols, validate="one_to_one")
    if not (
        (turn[["left", "straight", "right"]].sum(axis=1) == turn.vehicles)
        & (turn.vehicles == turn.main_demand)
        & (turn.vehicles + turn.confirmed_slip == turn.B_entries)
    ).all():
        raise ValueError("Turning totals or bypass")
    expected = turn.groupby("hour_utc")[["main_demand", "people"]].sum()
    if not (
        r.cars.eq(r.hour_utc.map(expected.main_demand)).all()
        and r.persons.eq(r.hour_utc.map(expected.people)).all()
    ):
        raise ValueError("Simulation totals differ from the selected counts")
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(out / "shared_demand.zip") as z:
        if len(z.namelist()) != 240 or len(set(z.namelist())) != 240:
            raise ValueError("Wrong demand archive")
        for h in manifest.itertuples():
            expected_hashes = blocks.get_group((h.hour_utc, h.seed)).iloc[0]
            for file, hash1, hash2 in [
                ("vehicles", h.turned_vehicles_sha256, expected_hashes.vehicles_sha256),
                ("people", h.people_sha256, expected_hashes.people_sha256),
            ]:
                data = z.read(h.case + "/" + file + ".rou.xml")
                if not hashlib.sha256(data).hexdigest() == hash1 == hash2:
                    raise ValueError("Archived demand fingerprint")
                if file == "vehicles":
                    from collections import Counter

                    hist = Counter()
                    for veh in ET.fromstring(data).findall("vehicle"):
                        a, w, _ = veh.get("id").split(".")
                        src, m = veh.get("route").split(".")
                        if a != src:
                            raise ValueError("Wrong origin")
                        hist[int(w), a, m] += 1
                    for t in turn[turn.hour_utc == h.hour_utc].itertuples():
                        if any(
                            hist[t.window, t.arm, m] != getattr(t, m)
                            for m in ["left", "straight", "right"]
                        ):
                            raise ValueError("Archived turns differ")
    cars = r.pivot(index=KEY, columns="mode", values="car_wait_total_s")
    peds = r.pivot(index=KEY, columns="mode", values="ped_wait_total_s")
    denom = blocks[["cars", "persons"]].first()
    pairs = pd.DataFrame(index=cars.index)
    pairs["group"] = [mapping[t] for t, s in cars.index]
    for metric, cnt, div in [("car", cars, denom.cars), ("ped", peds, denom.persons)]:
        for a, b in [("rf", "xgb"), ("rf", "fixed"), ("xgb", "fixed")]:
            pairs[f"{metric}_{a}_minus_{b}_s"] = (cnt[a] - cnt[b]) / div
    metric = "car_rf_minus_xgb_s"
    pairs["car_rf_minus_xgb_total_s"] = cars.rf - cars.xgb
    pairs["cars"] = denom.cars
    pairs["persons"] = denom.persons
    pairs = pairs.reset_index()
    bad_cases = set(zip(flag.hour_utc, flag.seed))
    pairs["any_safety_flag_in_three_runs"] = [k in bad_cases for k in zip(pairs.hour_utc,pairs.seed)]
    pairs.to_csv(out / "paired_differences.csv", index=False)
    comparison=[]
    for label,selected in [("all_paired_cohorts",pairs),("no_safety_flag_in_any_controller",pairs.loc[~pairs.any_safety_flag_in_three_runs])]:
        x=selected[metric]
        hm=selected.groupby("hour_utc")[metric].mean()
        comparison.append(dict(population=label,hours=len(hm),paired_cohorts=len(x),hour_equal_delta_s=hm.mean(),
                               cohort_equal_delta_s=x.mean(),vehicle_weighted_delta_s=np.average(x,weights=selected.cars),
                               rf_wins=int((x<0).sum()),ties=int((x==0).sum()),xgb_wins=int((x>0).sum())))
    pd.DataFrame(comparison).to_csv(out/"safety_sensitivity.csv",index=False)
    collisions=[]
    case_names=manifest.set_index(KEY)["case"]
    with zipfile.ZipFile(out/"shared_demand.zip") as z:
        for event in flag[flag.check=="collision"].itertuples():
            info=json.loads(event.detail)
            case=case_names.loc[(event.hour_utc,event.seed)]
            root=ET.fromstring(z.read(case+"/vehicles.rou.xml"))
            route_by_id={v.get("id"):v.get("route") for v in root.findall("vehicle")}
            collisions.append(dict(group=event.group,hour_utc=event.hour_utc,seed=event.seed,mode=event.mode,
                second=float(info["time"]),kind=info["type"],lane=info["lane"],
                collider=info["collider"],collider_move=route_by_id.get(info["collider"],"pedestrian"),
                victim=info["victim"],victim_move=route_by_id.get(info["victim"],"pedestrian")))
    pd.DataFrame(collisions,columns=["group","hour_utc","seed","mode","second","kind","lane","collider","collider_move","victim","victim_move"]).to_csv(out/"collision_events.csv",index=False)
    gr = p.pivot(index=["hour_utc", "origin_utc"], columns="mode", values="ew_green_s")
    reg = json.loads((out / "pilot_regression.json").read_text())
    pilot = {x["mode"]: x["car_wait_s"] for x in reg}
    pilot_delta = pilot["rf"] - pilot["xgb"]
    rs, ds, stats, hs = [], [], [], []
    for start, v in pairs.groupby("hour_utc"):
        x = v[metric]
        green = gr.loc[start]
        same = int(green.rf.eq(green.xgb).sum())
        if (
            same == 4
            and not (v[["car_rf_minus_xgb_s", "ped_rf_minus_xgb_s"]] == 0).all().all()
        ):
            raise ValueError("Identical signal plans differ under paired RNG")
        hs.append(
            dict(
                group=mapping[start],
                hour_utc=start,
                hour_local=pd.Timestamp(start).tz_convert("Europe/Vienna").isoformat(),
                cars=int(expected.loc[start, "main_demand"]),
                persons=int(expected.loc[start, "people"]),
                delta_mean_s=v.car_rf_minus_xgb_total_s.sum() / v.cars.sum(),
                delta_min_s=x.min(),
                delta_max_s=x.max(),
                rf_wins=int((x < 0).sum()),
                ties=int((x == 0).sum()),
                xgb_wins=int((x > 0).sum()),
                identical_green_quarters=same,
                max_green_delta_s=int(abs(green.rf - green.xgb).max()),
            )
        )
    hour_df = pd.DataFrame(hs)
    hour_df.to_csv(out / "hours.csv", index=False)
    for scope, groups in SCOPES.items():
        rr = r[r.group.isin(groups)]
        dd = d[d.group.isin(groups)]
        v = pairs[pairs.group.isin(groups)]
        mat = v.pivot(index="hour_utc", columns="seed", values=metric).sort_index()
        value = mat.to_numpy()
        x = v[metric]
        hour_totals = v.groupby("hour_utc")[["car_rf_minus_xgb_total_s", "cars"]].sum()
        hour_means = (
            hour_totals.car_rf_minus_xgb_total_s / hour_totals.cars
        ).to_numpy()
        ci = bootstrap(value, np.array([mapping[t] for t in mat.index]))
        loo = (hour_means.sum() - hour_means) / (len(hour_means) - 1)
        stats.append(
            dict(
                scope=scope,
                hours=len(mat),
                pairs=len(v),
                mean_delta_s=x.mean(),
                vehicle_weighted_delta_s=np.average(x, weights=v.cars),
                median_delta_s=x.median(),
                min_delta_s=x.min(),
                max_delta_s=x.max(),
                rf_wins=int((x < 0).sum()),
                ties=int((x == 0).sum()),
                xgb_wins=int((x > 0).sum()),
                rf_winning_hours=int((hour_means < 0).sum()),
                tied_hours=int((hour_means == 0).sum()),
                xgb_winning_hours=int((hour_means > 0).sum()),
                rf_gain_at_least_pilot=int((x <= pilot_delta).sum()),
                seed_ci_lo=ci[0],
                seed_ci_hi=ci[1],
                hour_seed_lo=ci[2],
                hour_seed_hi=ci[3],
                leave_one_hour_lo=loo.min(),
                leave_one_hour_hi=loo.max(),
                ped_max_abs_rf_xgb_s=v.ped_rf_minus_xgb_s.abs().max(),
            )
        )
        for m, f in rr.groupby("mode"):
            rs.append(
                dict(
                    scope=scope,
                    mode=m,
                    hours=len(mat),
                    runs=len(f),
                    car_wait_s=f.car_wait_s.mean(),
                    ped_wait_s=f.ped_wait_s.mean(),
                    vehicle_weighted_car_wait_s=f.car_wait_total_s.sum() / f.cars.sum(),
                    person_weighted_ped_wait_s=f.ped_wait_total_s.sum()
                    / f.persons.sum(),
                    vehicle_completion_pct=100 * f.cars_arrived.sum() / f.cars.sum(),
                    cars_total=f.cars.sum(),
                    cars_arrived=f.cars_arrived.sum(),
                    cars_not_inserted=f.not_inserted.sum(),
                    persons_total=f.persons.sum(),
                    persons_cleared=f.ped_cleared.sum(),
                    persons_waiting_end=f.ped_waiting.sum(),
                )
            )
        for (m, arm), f in dd.groupby(["mode", "arm"]):
            row = dict(scope=scope, mode=m, arm=arm, runs=len(f))
            for col in [
                "car_mean_wait_s",
                "ped_mean_wait_s",
                "mean_queue",
                "p95_queue",
                "mean_awaiting_insertion",
            ]:
                row[col] = f[col].mean()
            row["cars_not_inserted"] = f.cars_not_inserted.sum()
            ds.append(row)
    summary = pd.DataFrame(rs)
    arms = pd.DataFrame(ds)
    stability = pd.DataFrame(stats)
    summary.to_csv(out / "summary.csv", index=False)
    arms.to_csv(out / "direction_summary.csv", index=False)
    stability.to_csv(out / "stability.csv", index=False)
    status = dict(
        operating_policy="west_then_east",
        ew_simultaneous_release_seconds=int(r.ew_simultaneous_release_seconds.sum()),
        pedestrian_signal_mismatch_seconds=int(r.pedestrian_signal_mismatch_seconds.sum()),
        paired_cohorts=len(cars),
        runs=len(r),
        checked_signal_seconds=int(r.checked_seconds.sum()),
        signals_per_second=16,
        total_signal_states=int(r.checked_seconds.sum()) * 16,
        excluded_confirmed_slip_in_12_distinct_hours=int(audit.confirmed_slip.sum()),
        paired_input_files=240,
        same_rf_xgb_green_windows=int(gr.rf.eq(gr.xgb).sum()),
        total_green_windows=len(gr),
        hours_with_identical_rf_xgb_plan=int(
            hour_df.identical_green_quarters.eq(4).sum()
        ),
        max_ew_green_difference_s=int((gr.rf - gr.xgb).abs().max()),
        sumo_flags=nflag,
        cohorts_with_any_safety_flag=len(bad_cases),
        max_abs_fcd_vs_trip_car_mean_s=float((r.fcd_car_wait_s-r.car_wait_s).abs().max()),
        max_fcd_stop_abs_difference_s=float(r.fcd_stop_abs_difference_s.max()),
        cases_with_fcd_difference=int((r.fcd_stop_abs_difference_s > 0).sum()),
        max_within_pair_ped_wait_range_s=float(
            (blocks.ped_wait_s.max() - blocks.ped_wait_s.min()).max()
        ),
        reference_rf_minus_xgb_s=pilot_delta,
        bootstrap_draws=DRAWS,
    )
    (out / "verification.json").write_text(
        json.dumps(status, indent=2), encoding="utf8"
    )
    from plot_results import figures

    figures(out, summary, arms, pairs, hour_df, pilot_delta)
    print(
        stability[
            [
                "scope",
                "mean_delta_s",
                "rf_wins",
                "ties",
                "xgb_wins",
                "rf_winning_hours",
                "tied_hours",
                "xgb_winning_hours",
                "hour_seed_lo",
                "hour_seed_hi",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    summarize(p.parse_args().out.resolve())
