"""C1 · Ablation: what XGBoost and SVR each contribute, on all 424 June hours.

  python -m group_c.evaluation.ablation simulate   # 4 schemes x 424 h, with SUMO per-vehicle trip output
  python -m group_c.evaluation.ablation analyze    # -> results/ablation_wait.csv, ablation_vehicle_waits.csv

Schemes
  fixed_a0         original fixed timing (25, 45, 32, 24)
  svr_persistence  SVR only: SVR fed with the last 15-minute counts instead of the XGBoost forecast
  xgb_prop         XGBoost only: green split proportional to the forecast critical flows, no SVR
  svr_xgb          our method: XGBoost forecast -> SVR
"""

import argparse
import os
import xml.etree.ElementTree as ET

import pandas as pd

from group_b.timing.sumo import replay as T
from group_b.timing.sumo import scene as S
from group_c.evaluation.common import BASE, RESULTS, add_run_options, collect, episodes, simulate, wait_per_car

SCHEMES = ["fixed_a0", "svr_persistence", "xgb_prop", "svr_xgb"]


def with_tripinfo(path):
    """Add SUMO trip output to B's unchanged replay by wrapping libsumo.start."""
    import libsumo
    original = libsumo.start

    def start(cmd, *a, **k):
        return original(list(cmd) + ["--tripinfo-output", str(path), "--tripinfo-output.write-unfinished", "true"], *a, **k)

    return libsumo, original, start


def vehicle_waits(route_file, trip_file, horizon=4 * S.WINDOW):
    """Wait of every car planned in windows 1-3, including time spent waiting to enter the network."""
    planned = {}
    for v in ET.parse(route_file).getroot().iter("vehicle"):
        dep = float(v.get("depart"))
        if dep >= S.WINDOW:
            arm, turn = v.get("route").split(".")
            planned[v.get("id")] = (dep, arm, turn)
    trips = {t.get("id"): t for t in ET.parse(trip_file).getroot().iter("tripinfo")}
    out = []
    for vid, (dep, arm, turn) in planned.items():
        t = trips.get(vid)
        if t is None:
            wait, status = horizon - dep, "not_inserted"
        else:
            wait = float(t.get("departDelay")) + float(t.get("waitingTime"))
            status = "finished" if float(t.get("arrival")) >= 0 else "in_network"
        out.append({"vid": vid, "arm": arm, "turn": turn, "depart": dep, "wait": wait, "status": status})
    return out


def hour_rows(root, e, schemes):
    rows, tmp = [], root / "tmp"
    tmp.mkdir(exist_ok=True)
    for scheme in schemes:
        trip = tmp / f"{e['key']}-{scheme}-{os.getpid()}.trips.xml"
        lib, original, start = with_tripinfo(trip)
        lib.start = start
        try:
            windows = simulate(root, e, scheme, tag="pv_" + scheme)
        finally:
            lib.start = original
        rows += [{"kind": "window", "policy": scheme, **w} for w in windows]
        rows += [{"kind": "vehicle", "policy": scheme, "key": e["key"], **v}
                 for v in vehicle_waits(root / "demand" / f"{e['key']}.rou.xml", trip)]
        trip.unlink(missing_ok=True)
    return rows


def run(a):
    root = a.output.resolve()
    eps = episodes(root)[: a.limit or None]
    df = pd.DataFrame(collect(root, "june_pervehicle", eps, hour_rows, SCHEMES, a.workers))
    T.write_csv(df[df.kind == "window"].drop(columns=["vid", "arm", "turn", "depart", "wait", "status"], errors="ignore"),
                root / "june_pervehicle_windows.csv", index=False)
    veh = df[df.kind == "vehicle"][["policy", "key", "vid", "arm", "turn", "depart", "wait", "status"]]
    T.write_csv(veh, root / "june_vehicle_waits.csv.gz", index=False, compression="gzip")


def analyze(a):
    root = a.output.resolve()
    RESULTS.mkdir(parents=True, exist_ok=True)
    q = wait_per_car(pd.read_csv(root / "june_pervehicle_windows.csv"), "policy").loc[SCHEMES]
    t = pd.DataFrame({"wait_per_car": q, "reduction_pct": 100 * (1 - q / q[BASE])})
    t.to_csv(RESULTS / "ablation_wait.csv")

    # per-vehicle view: typical and unlucky cars
    v = pd.read_csv(root / "june_vehicle_waits.csv.gz")
    stats = v.groupby("policy").wait.agg(
        vehicles="size", mean="mean", median="median", p90=lambda s: s.quantile(0.9),
        p95=lambda s: s.quantile(0.95), over_180s=lambda s: (s > 180).mean()).loc[SCHEMES]
    stats.to_csv(RESULTS / "ablation_vehicle_waits.csv")
    print(t.round(2).to_string())
    print(stats.round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["simulate", "analyze"])
    add_run_options(p)
    a = p.parse_args()
    run(a) if a.stage == "simulate" else analyze(a)


if __name__ == "__main__":
    main()
