"""Shared pieces of the C1 evaluation: paths, June episodes, timing schemes, parallel runs, statistics.

Everything that drives SUMO is B's code (group_b/timing/sumo): `replay.run` simulates one hour in four
15-minute windows, `allocations.search_allocation` is B's SVR decision search. Window 0 of every hour is a
shared warm-up on the original plan; windows 1-3 are decided by the scheme under test.
"""

from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from group_b.timing.sumo import replay as T
from group_b.timing.sumo.allocations import (BASE_ALLOCATION, GREEN_BUDGET, MAX_GREEN, MIN_GREEN, feasible,
                                             search_allocation)

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUN = REPO / "runs/c1_june"                      # simulation outputs (not in git)
RESULTS, FIGURES = HERE / "results", HERE / "figures"
XGB = REPO / "group_b/forecast/xgb.joblib"
SVR = REPO / "group_b/timing/svr.joblib"

BASE, MAIN = "fixed_a0", "svr_xgb"               # original fixed timing (25, 45, 32, 24) vs our method
FIXED = [f"fixed_a{k}" for k in range(15)]       # B's 15 training allocations held fixed
SOURCES = {"svr_xgb": "forecast", "svr_persistence": "forecast_persistence"}
SEED = 20250601


def add_run_options(p):
    p.add_argument("--output", type=Path, default=RUN)
    p.add_argument("--data", type=Path, default=REPO / "data/model_data")
    p.add_argument("--traffic", type=Path, default=REPO / "runs/forecast")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--limit", type=int, default=0, help="only the first N hours (trial runs)")


def episodes(root, split="test"):
    return [e for e in T.settings(root)[0]["episodes"] if e["split"] == split]


def collect(root, stage, eps, function, extra, workers):
    """Run `function(root, episode, extra)` for every hour in parallel; finished hours are checkpointed."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return T.collect(pool, root, stage, eps, function, extra)


# ---------------------------------------------------------------- timing schemes
_SVR = None


def svr_pick(forecast_window, queue):
    """B's SVR decision: score candidate green splits for this forecast and queue, keep the best."""
    global _SVR
    if _SVR is None:
        bundle = joblib.load(SVR)
        assert bundle["model_features"] == T.FEATURES
        _SVR = bundle["model"]

    def predict(allocations):
        rows = [T.score(forecast_window, queue, plan) for plan in allocations]
        return _SVR.predict(pd.DataFrame(rows, columns=T.FEATURES))

    return tuple(int(v) for v in search_allocation(predict))


def critical_flows(forecast_window):
    d = dict(zip(T.TARGETS, forecast_window))
    return [
        max(d["north_straight"] + d["north_right"], d["south_straight"] + d["south_right"]),
        max(d["north_left"], d["south_left"]),
        max(d["east_straight"] + d["east_right"], d["west_straight"] + d["west_right"]),
        max(d["east_left"], d["west_left"]),
    ]


def proportional_allocation(forecast_window):
    """XGBoost only: split the 126 s green budget in proportion to each stage's critical flow (B's min/max greens)."""
    w = critical_flows(forecast_window)
    if sum(w) <= 0:
        return tuple(BASE_ALLOCATION)
    x, free, budget = [0.0] * 4, set(range(4)), float(GREEN_BUDGET)
    while free:
        total = sum(w[i] for i in free)
        share = {i: (budget * w[i] / total if total > 0 else budget / len(free)) for i in free}
        clipped = next(((i, MIN_GREEN[i]) for i in free if share[i] < MIN_GREEN[i]), None) or \
            next(((i, MAX_GREEN[i]) for i in free if share[i] > MAX_GREEN[i]), None)
        if clipped is None:
            for i in free:
                x[i] = share[i]
            break
        i, v = clipped
        x[i] = v
        free.remove(i)
        budget -= v
    out = [int(math.floor(v)) for v in x]
    order = sorted(range(4), key=lambda i: -(x[i] - out[i]))
    k = 0
    while sum(out) < GREEN_BUDGET:
        i = order[k % 4]
        if out[i] < MAX_GREEN[i]:
            out[i] += 1
        k += 1
    alloc = tuple(int(v) for v in out)
    assert feasible(alloc), (alloc, w)
    return alloc


def chooser(e, scheme):
    """Decision for window j given the queue q. Window 0 is always the original plan.

    fixed_aK         candidate K of B's 15 allocations held fixed (K = 0: original timing (25, 45, 32, 24))
    svr_xgb          XGBoost forecast -> SVR (our method)
    svr_persistence  last 15-minute counts -> SVR (SVR only, no XGBoost)
    xgb_prop         XGBoost forecast -> proportional split (XGBoost only, no SVR)
    """
    if scheme.startswith("fixed_a"):
        k = int(scheme[len("fixed_a"):])
        return lambda j, q: 0 if j == 0 else k
    if scheme == "xgb_prop":
        return lambda j, q: 0 if j == 0 else proportional_allocation(e["forecast"][j])
    source = e[SOURCES[scheme]]
    return lambda j, q: 0 if j == 0 else svr_pick(source[j], q)


def simulate(root, e, scheme, tag=None):
    """One June hour under one scheme: four 15-minute window rows from B's replay."""
    with threadpool_limits(limits=1):
        return T.run(root, e, tag or scheme, 4, chooser(e, scheme), measure_north_left=True)


# ---------------------------------------------------------------- statistics
def day_bootstrap(day, num, den=None, rng=None, b=10_000):
    """95% CI of sum(num)/sum(den) (or mean(num)), resampling whole days."""
    days = np.unique(day)
    idx = {d: np.flatnonzero(day == d) for d in days}
    num_d = np.array([num[idx[d]].sum() for d in days])
    den_d = np.array([(den[idx[d]] if den is not None else np.ones(len(idx[d]))).sum() for d in days])
    draws = rng.integers(0, len(days), size=(b, len(days)))
    return np.percentile(num_d[draws].sum(1) / den_d[draws].sum(1), [2.5, 97.5])


def decided(df):
    """Windows 1-3 only (window 0 is the shared warm-up)."""
    return df[df.window_index >= 1]


def wait_per_car(df, by):
    """Main metric: stopped vehicle-seconds (sampled every 5 s, incl. vehicles not yet inserted) / planned cars."""
    g = decided(df).groupby(by)[["vehicle_wait_seconds", "planned_cars"]].sum()
    return g.vehicle_wait_seconds / g.planned_cars


# ---------------------------------------------------------------- variants (sensitivity, robustness)
def variant_rows(root, e, schemes):
    """One modified June hour (other seed or scaled demand) under each scheme."""
    return [{**r, "policy": s, "base_key": e["base_key"], "variant": e["variant"]}
            for s in schemes for r in simulate(root, e, s)]


def compare_variants(rows):
    """Wait per vehicle of the original timing vs our method for every variant, paired by hour."""
    g = decided(rows).groupby(["variant", "base_key", "policy"])[["vehicle_wait_seconds", "planned_cars"]].sum()
    g = g.unstack("policy")
    wait, cars = g["vehicle_wait_seconds"], g["planned_cars"][BASE]
    saved = wait[BASE] - wait[MAIN]
    t = pd.DataFrame({"base_s": wait[BASE], "ours_s": wait[MAIN], "cars": cars, "saved": saved}).groupby("variant").agg(
        base=("base_s", "sum"), ours=("ours_s", "sum"), cars=("cars", "sum"), hours=("saved", "size"),
        better_hours=("saved", lambda s: int((s > 0.5).sum())))
    t["base_s_per_car"], t["ours_s_per_car"] = t.base / t.cars, t.ours / t.cars
    t["reduction_pct"] = 100 * (1 - t.ours / t.base)
    per_hour = (saved / cars).rename("saved_s_per_car")
    return t.drop(columns=["base", "ours"]), per_hour
