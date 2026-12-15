"""Sensitivity: how does the saving change when June traffic is lighter or heavier?

Every June hour is re-run with vehicle demand scaled to 0.8-1.3x (cars removed or duplicated at random
times inside their 15-minute window). The XGBoost forecast is recomputed from equally scaled history,
so the method sees the new traffic level. Pedestrians are unchanged.

  python -m group_c.evaluation.sensitivity simulate   # 424 hours x 5 scales x 2 schemes
  python -m group_c.evaluation.sensitivity analyze    # -> results/sensitivity_demand.csv
"""

import argparse
import copy
import random
import xml.etree.ElementTree as ET

import joblib
import numpy as np
import pandas as pd

from group_b.forecast.training.data_and_metrics import HISTORY
from group_b.timing.sumo import replay as T
from group_b.timing.sumo import scene as S
from group_c.evaluation.common import (BASE, MAIN, RESULTS, XGB, add_run_options, collect, compare_variants,
                                       episodes, variant_rows)

SCALES = [0.8, 0.9, 1.1, 1.2, 1.3]


def scaled_route(src, dst, k, rng):
    """Write a route file with k times the cars; returns the car count of each 15-minute window."""
    root = ET.parse(src).getroot()
    head = [c for c in root if c.tag in ("vType", "route")]
    persons = [c for c in root if c.tag == "person"]
    cars = [c for c in root if c.tag == "vehicle"]
    keep = [c for c in cars if k >= 1 or rng.random() < k]
    extra = []
    if k > 1:
        by_window = {}
        for c in cars:
            by_window.setdefault(int(float(c.get("depart")) // S.WINDOW), []).append(c)
        for w, group in sorted(by_window.items()):
            for n in range(int(round((k - 1) * len(group)))):
                c = copy.deepcopy(rng.choice(group))
                c.set("id", f"{c.get('id')}x{n}")
                c.set("depart", f"{w * S.WINDOW + rng.random() * S.WINDOW:.3f}")
                extra.append(c)
    new = ET.Element("routes")
    for c in head + sorted(persons + keep + extra, key=lambda c: float(c.get("depart"))):
        new.append(c)
    S.xml(dst, new)
    departs = [float(c.get("depart")) for c in keep + extra]
    return np.histogram(departs, bins=[i * S.WINDOW for i in range(5)])[0].tolist()


def scale_variants(root, traffic):
    x = pd.read_csv(traffic / "dataset/X_test.csv.gz", index_col=0)
    x.index = pd.to_datetime(x.index, utc=True)
    model = joblib.load(XGB)
    out = []
    for k in SCALES:
        xs = x.copy()
        xs[HISTORY] = xs[HISTORY] * k
        pred = pd.DataFrame(np.maximum(model["estimator"].predict(xs), 0), index=xs.index, columns=T.TARGETS)
        for e in episodes(root):
            v = copy.deepcopy(e)
            v.update(base_key=e["key"], variant=f"x{k}", key=f"{e['key']}_k{k}")
            t = pd.Timestamp(e["origin"])
            v["forecast"] = pred.loc[pd.date_range(t, periods=4, freq="15min"), T.TARGETS].round(6).values.tolist()
            v["car_counts"] = scaled_route(root / "demand" / f"{e['key']}.rou.xml", root / "demand" / f"{v['key']}.rou.xml",
                                           k, random.Random(f"{e['key']}|{k}"))
            out.append(v)
    return out


def run(a):
    root = a.output.resolve()
    eps = scale_variants(root, a.traffic)[: a.limit or None]
    rows = collect(root, "june_scale", eps, variant_rows, [BASE, MAIN], a.workers)
    T.write_csv(pd.DataFrame(rows), root / "june_scale_15min.csv", index=False)


def analyze(a):
    root = a.output.resolve()
    scaled = pd.read_csv(root / "june_scale_15min.csv")
    actual = pd.read_csv(root / "june_closed_15min.csv")          # x1.0 is the June run itself
    actual = actual[actual.policy.isin([BASE, MAIN])]
    rows = pd.concat([actual.assign(variant="x1.0", base_key=actual.key), scaled], ignore_index=True)
    t, _ = compare_variants(rows)
    t.index = [float(v[1:]) for v in t.index]
    t = t.rename_axis("scale").sort_index()
    t.to_csv(RESULTS / "sensitivity_demand.csv")
    print(t.round(2).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["simulate", "analyze"])
    add_run_options(p)
    a = p.parse_args()
    run(a) if a.stage == "simulate" else analyze(a)


if __name__ == "__main__":
    main()
