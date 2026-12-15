"""Robustness: does the result depend on SUMO's random seed?

100 randomly sampled June hours are re-run with 5 new seeds under the original timing and our method.
A new seed changes pedestrian arrival jitter and SUMO's driver randomness; the vehicles stay the same.

  python -m group_c.evaluation.robustness simulate   # 100 hours x 5 seeds x 2 schemes
  python -m group_c.evaluation.robustness analyze    # -> results/robustness_seeds.csv, robustness_per_hour.csv
"""

import argparse
import copy
import random
from zipfile import ZipFile

import pandas as pd

from group_b.timing.sumo import replay as T
from group_b.timing.sumo import scene as S
from group_c.evaluation.common import (BASE, MAIN, RESULTS, add_run_options, collect, compare_variants, episodes,
                                       variant_rows)

N_HOURS, SEEDS = 100, [1, 2, 3, 4, 5]


def seed_variants(root, data):
    """Same hours and cars, new seed; pedestrians are re-generated with B's demand builder."""
    picked = sorted(random.Random(2025).sample(episodes(root), N_HOURS), key=lambda e: e["key"])
    out = []
    for s in SEEDS:
        for e in picked:
            v = copy.deepcopy(e)
            v.update(base_key=e["key"], variant=f"seed{s}", key=f"{e['key']}_r{s}", seed=e["seed"] + 100_000 * s,
                     origin=pd.Timestamp(e["origin"]))
            out.append(v)
    with ZipFile(data / "2025-06.zip") as z, z.open("pedestrian_crosswalks_15min.csv.gz") as f:
        ped = pd.read_csv(f, compression="gzip", index_col=0)
    ped.index = pd.to_datetime(ped.index, utc=True)
    S.make_demand(root / "demand", out, data, ped)
    for v in out:
        v["origin"] = v["origin"].isoformat()
    return out


def run(a):
    root = a.output.resolve()
    eps = seed_variants(root, a.data)[: a.limit or None]
    rows = collect(root, "june_seeds", eps, variant_rows, [BASE, MAIN], a.workers)
    T.write_csv(pd.DataFrame(rows), root / "june_seeds_15min.csv", index=False)


def analyze(a):
    root = a.output.resolve()
    seeds = pd.read_csv(root / "june_seeds_15min.csv")
    original = pd.read_csv(root / "june_closed_15min.csv")       # the original seed, from the June run
    original = original[original.key.isin(seeds.base_key) & original.policy.isin([BASE, MAIN])]
    rows = pd.concat([original.assign(variant="seed0", base_key=original.key), seeds], ignore_index=True)
    t, per_hour = compare_variants(rows)
    t.to_csv(RESULTS / "robustness_seeds.csv")
    spread = per_hour.groupby("base_key").agg(["mean", "std", "min", "max"])
    spread.to_csv(RESULTS / "robustness_per_hour.csv")
    print(t.round(2).to_string())
    print("hours better under every seed:", int((spread["min"] > 0).sum()), "/", len(spread),
          "| mean std of saving across seeds:", round(spread["std"].mean(), 2), "s/veh")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["simulate", "analyze"])
    add_run_options(p)
    a = p.parse_args()
    run(a) if a.stage == "simulate" else analyze(a)


if __name__ == "__main__":
    main()
