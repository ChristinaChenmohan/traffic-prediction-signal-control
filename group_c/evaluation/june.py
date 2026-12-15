"""June evaluation: our method (XGBoost + SVR) vs the original fixed timing on 424 unseen June hours.

  python -m group_c.evaluation.june prepare    # build May/June hours, demand files and forecasts
  python -m group_c.evaluation.june may        # May: reproduce B, pick the best fixed plan (before June is used)
  python -m group_c.evaluation.june simulate   # June: 15 fixed plans + our method on every hour
  python -m group_c.evaluation.june analyze    # paired tests and hour-of-day table -> results/
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from group_b.forecast.training.data_and_metrics import HISTORY
from group_b.timing.sumo import replay as T
from group_b.timing.sumo import scene as S
from group_c.evaluation.common import (BASE, FIXED, MAIN, REPO, RESULTS, SEED, XGB, add_run_options, collect,
                                       day_bootstrap, decided, episodes, simulate)

SCHEMES = [MAIN] + FIXED


# ---------------------------------------------------------------- simulation
def read(path):
    x = pd.read_csv(path, index_col=0)
    x.index = pd.to_datetime(x.index, utc=True)
    return x


def prepare(a):
    """Build the May and June hours exactly as B built May, with XGBoost, last-window and true flows."""
    root = a.output.resolve()
    if (root / "pilot_inputs.json").exists():
        raise FileExistsError("hours are already prepared")
    root.mkdir(parents=True, exist_ok=True)
    mapping = S.make_network(root / "scene", a.runtime)
    actions = [list(x) for x in S.action_grid(mapping)]
    S.write_signal_programs(root / "scene/signal_programs.add.xml", mapping, actions)
    assert json.loads((REPO / "group_b/timing/sumo/signal_map.json").read_text()) == \
        json.loads((root / "scene/signal_map.json").read_text())

    model = joblib.load(XGB)
    flows, peds = {}, []
    for month, split in ((5, "validation"), (6, "test")):
        x, y = read(a.traffic / f"dataset/X_{split}.csv.gz"), read(a.traffic / f"dataset/y_{split}.csv.gz")
        flows[month] = {
            "x": x,
            "forecast": pd.DataFrame(np.maximum(model["estimator"].predict(x), 0), index=x.index, columns=T.TARGETS),
            "forecast_persistence": pd.DataFrame(x[HISTORY[-12:]].to_numpy(float), index=x.index, columns=T.TARGETS),
            "forecast_oracle": y.astype(float),
        }
        with ZipFile(a.data / f"2025-{month:02d}.zip") as z, z.open("pedestrian_crosswalks_15min.csv.gz") as f:
            peds.append(pd.read_csv(f, compression="gzip", index_col=0))
    ped = pd.concat(peds)
    ped.index = pd.to_datetime(ped.index, utc=True)

    forecasts = pd.concat([flows[5]["forecast"], flows[6]["forecast"]])
    features, blocks = S.spanning_data(forecasts, ped, all_hours=True)
    eps = [{"origin": t, "seed": 410 + 1000 * m + i, "key": f"{m:02d}_{i:03d}", "split": split}
           for m, split in ((5, "validation"), (6, "test")) for i, t in enumerate(blocks[m])]
    (root / "demand").mkdir(exist_ok=True)
    S.make_demand(root / "demand", eps, a.data, features)

    for e in eps:
        t, f = e["origin"], flows[e["origin"].month]
        for name in ("forecast", "forecast_persistence", "forecast_oracle"):
            e[name] = f[name].loc[pd.date_range(t, periods=4, freq="15min"), T.TARGETS].round(6).values.tolist()
        local = t.tz_convert("Europe/Vienna")
        e["origin"], e["local_origin"] = t.isoformat(), local.isoformat()
        e["weekend"] = bool(local.dayofweek >= 5)
        e["holiday"] = bool(f["x"].loc[t, "is_public_holiday"])

    T.atomic_json(root / "pilot_inputs.json", {
        "episodes": eps, "actions": actions, "action_columns": S.CH, "targets": T.TARGETS,
        "first_wave_reference": 0, "flexible_allocations": True, "time_resolution": S.WINDOW,
        "cycle_seconds": mapping["cycle_seconds"], "pedestrian_yellow_seconds": mapping["pedestrian_yellow"],
        "queue_sample_seconds": T.SAMPLE, "full_hours": True})
    print("hours:", {m: len(b) for m, b in blocks.items()})


def hour_rows(root, e, schemes):
    return [{**r, "policy": s} for s in schemes for r in simulate(root, e, s)]


def run_split(a, stage, split, out_name):
    root = a.output.resolve()
    eps = episodes(root, split)[: a.limit or None]
    df = pd.DataFrame(collect(root, stage, eps, hour_rows, SCHEMES, a.workers))
    df = df[df.policy.isin(SCHEMES)].sort_values(["key", "policy", "window_index"])
    T.write_csv(df, root / out_name, index=False)
    return df


def may(a):
    """Reproduce B's May result and choose the best fixed plan on May only."""
    root = a.output.resolve()
    df = run_split(a, "may_closed", "validation", "may_closed_15min.csv")
    g = decided(df).groupby("policy").agg(wait=("vehicle_wait_seconds", "sum"), cars=("planned_cars", "sum"),
                                          end_queue=("end_queue", "mean"), windows=("end_queue", "size"))
    g["wait_per_car"] = g.wait / g.cars
    g["selection_cost"] = g.wait + T.END_WEIGHT * g.end_queue * g.windows
    T.write_csv(g.sort_values("selection_cost"), root / "may_policy_comparison.csv")
    best = g.loc[FIXED].selection_cost.idxmin()
    T.atomic_json(root / "fixed_selected.json", {"policy": best, "allocation": T.settings(root)[0]["actions"][int(best[7:])]})
    print(g.sort_values("selection_cost").round(2).to_string())


# ---------------------------------------------------------------- analysis
def hourly(closed, eps):
    """One row per (scheme, hour) over windows 1-3."""
    g = decided(closed).groupby(["policy", "key"])
    h = pd.DataFrame({"wait": g.vehicle_wait_seconds.sum(), "cars": g.planned_cars.sum(),
                      "ped_wait": g.pedestrian_wait_seconds.sum(), "people": g.planned_people.sum(),
                      "end_queue": g.end_queue.mean(), "collisions": g.episode_collision_warning_count.max(),
                      "teleports": g.episode_teleport_warning_count.max()}).reset_index()
    meta = pd.DataFrame([{"key": e["key"], "local": e["local_origin"][:19], "off": e["weekend"] or e["holiday"]}
                         for e in eps]).set_index("key")
    h = h.join(meta, on="key")
    local = pd.to_datetime(h.local)
    h["day"], h["hour"] = local.dt.strftime("%m-%d"), local.dt.hour
    h["day_type"] = np.where(h.off, "weekend_holiday", "weekday")
    return h.drop(columns=["local", "off"])


def paired(h, a, b, rng, label):
    """Wait per vehicle of scheme a vs scheme b, paired by hour, with a 95% day-block bootstrap CI."""
    x = h[h.policy == a].set_index("key")
    y = h[h.policy == b].set_index("key").loc[x.index]
    d = (x.wait - y.wait).to_numpy()
    lo, hi = day_bootstrap(x.day.to_numpy(), d, x.cars.to_numpy(), rng)
    base = y.wait.sum() / x.cars.sum()
    days = (x.groupby("day").wait.sum() - y.groupby("day").wait.sum())
    return {"comparison": label, "scheme": a, "against": b, "hours": len(d), "days": x.day.nunique(),
            "against_s_per_car": base, "scheme_s_per_car": x.wait.sum() / x.cars.sum(),
            "saving_pct": -100 * d.sum() / y.wait.sum(), "ci_low_pct": -100 * hi / base, "ci_high_pct": -100 * lo / base,
            "better_hours": int((d < -0.5).sum()), "worse_hours": int((d > 0.5).sum()),
            "better_days": int((days < 0).sum()), "vehicle_hours_saved": -d.sum() / 3600,
            "wilcoxon_p": float(wilcoxon(d).pvalue)}


def by_hour_of_day(h):
    """Average wait per vehicle for each clock hour, weekdays vs weekends (Figure 1)."""
    x = h[h.policy == MAIN].set_index("key")
    y = h[h.policy == BASE].set_index("key").loc[x.index]
    d = x[["day_type", "hour", "cars"]].assign(base_wait=y.wait, wait=x.wait)
    t = d.groupby(["day_type", "hour"]).agg(hours=("cars", "size"), cars=("cars", "sum"),
                                            base_wait=("base_wait", "sum"), wait=("wait", "sum")).reset_index()
    t["base_s_per_car"], t["ours_s_per_car"] = t.base_wait / t.cars, t.wait / t.cars
    return t.drop(columns=["base_wait", "wait"])


def analyze(a):
    run = a.output.resolve()
    RESULTS.mkdir(parents=True, exist_ok=True)
    may_best = json.loads((run / "fixed_selected.json").read_text())["policy"]
    pd.read_csv(run / "may_policy_comparison.csv", index_col=0).to_csv(RESULTS / "may_policy_comparison.csv")
    h = hourly(pd.read_csv(run / "june_closed_15min.csv"), episodes(run, "test"))
    rng = np.random.default_rng(SEED)

    # scheme totals: vehicles, pedestrians, queues, safety warnings
    s = h[h.policy.isin([BASE, may_best, MAIN])].groupby("policy").agg(
        cars=("cars", "sum"), wait=("wait", "sum"), people=("people", "sum"), ped_wait=("ped_wait", "sum"),
        end_queue=("end_queue", "mean"), collisions=("collisions", "max"), teleports=("teleports", "max"))
    s["wait_per_car"], s["ped_wait_per_person"] = s.wait / s.cars, s.ped_wait / s.people
    s.loc[[BASE, may_best, MAIN]].to_csv(RESULTS / "june_schemes.csv")

    # paired tests: overall, against the best May plan, by day type, by demand quintile
    tests = [paired(h, MAIN, BASE, rng, "overall"), paired(h, MAIN, may_best, rng, "vs best fixed plan from May")]
    for dt in ("weekday", "weekend_holiday"):
        tests.append(paired(h[h.day_type == dt], MAIN, BASE, rng, dt))
    cars = h[h.policy == MAIN].set_index("key").cars
    for q, keys in cars.groupby(pd.qcut(cars, 5, labels=[f"demand Q{i}" for i in range(1, 6)]), observed=True):
        tests.append(paired(h[h.key.isin(keys.index)], MAIN, BASE, rng, q))
    tests = pd.DataFrame(tests)
    tests.to_csv(RESULTS / "june_tests.csv", index=False)

    by_hour_of_day(h).to_csv(RESULTS / "june_by_hour.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(2).to_string())
    print(tests.round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["prepare", "may", "simulate", "analyze"])
    p.add_argument("--runtime", type=Path, help="SUMO runtime folder used to build the network")
    add_run_options(p)
    a = p.parse_args()
    {"prepare": prepare, "may": may, "analyze": analyze,
     "simulate": lambda a: run_split(a, "june_closed", "test", "june_closed_15min.csv")}[a.stage](a)


if __name__ == "__main__":
    main()
