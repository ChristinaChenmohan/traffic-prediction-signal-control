"""Freeze a seed-42 sample from the published six-month entry ledgers."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results"
SEED = 42
ARMS = ("north", "east", "south", "west")
TURNS = ("left", "straight", "right")
REPAIRS = ("inferred_east_outlet", "observed_after_short_gap", "observed_after_isolated_jump")
METHOD = "equal_probability_systematic_sorted_by_utc_month_local_time_then_event"
TIME_BANDS = ("00-05", "06-09", "10-15", "16-19", "20-23")
MONTHS = tuple(f"2025-{i:02d}" for i in range(1, 7))
COLUMNS = ("object_id", "source_day_utc", "first_in_ms", "entry_arm", "exit_arm",
           "object_type", "turn", "status", "repair_method", "first_out_ms",
           "outlet_confirmed_at_ms", "tracking_points")


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_population(data):
    parts, hashes = [], {}
    for month in MONTHS:
        path = data / f"{month}.zip"
        hashes[path.name] = file_sha(path)
        with ZipFile(path) as pack, pack.open("vehicle_turns.csv.gz") as stream:
            part = pd.read_csv(
                stream, compression="gzip", usecols=COLUMNS, keep_default_na=False,
                dtype={**{k: "category" for k in ("source_day_utc", "entry_arm", "exit_arm",
                                                  "object_type", "turn", "status", "repair_method")},
                       "first_out_ms": "string", "outlet_confirmed_at_ms": "string"},
            )
        entry = pd.to_datetime(part.first_in_ms, unit="ms", utc=True)
        if not entry.dt.strftime("%Y-%m").eq(month).all():
            raise ValueError(f"{path.name}: event outside the entry month")
        part["entry_month_utc"] = month
        local_hour = entry.dt.tz_convert("Europe/Vienna").dt.hour
        part["local_time_band"] = pd.cut(local_hour, [-1, 5, 9, 15, 19, 23], labels=TIME_BANDS)
        part["group"] = part.repair_method.astype("string").where(part.repair_method.ne(""), "direct")
        part.loc[part.turn.isin(("unknown", "u_turn")), "group"] = part.turn.astype("string")
        parts.append(part)
    population = pd.concat(parts, ignore_index=True)
    allowed = {"direct", "unknown", "u_turn", *REPAIRS}
    if (
        not population.group.isin(allowed).all()
        or not population.entry_arm.isin(ARMS).all()
        or not population.turn.isin((*TURNS, "unknown", "u_turn")).all()
        or not population.loc[population.repair_method.ne(""), "turn"].isin(TURNS).all()
        or not population.object_type.eq("vehicle").all()
        or not population.object_id.is_unique
    ):
        raise ValueError("Unexpected ledger category, duplicate ID or out-of-scope entry")
    return population, hashes


def budget(arm, kind):
    if kind == "direct":
        return 30 if arm in ("north", "west") else 18
    if kind == "unknown":
        return 10 if arm in ("north", "west") else 4
    if kind == "u_turn":
        return 2
    return dict(zip(REPAIRS, (18, 18, 14)))[kind]


def allocate(costs, total):
    """Split a quota evenly over existing turns, redistributing only within a group."""
    counts = dict.fromkeys(costs, 0)
    for _ in range(min(total, sum(costs.values()))):
        available = [turn for turn in costs if counts[turn] < costs[turn]]
        option = min(available, key=lambda turn: (counts[turn], turn))
        counts[option] += 1
    return counts


def systematic(population_size, sample_size, rng):
    if not 0 <= sample_size <= population_size:
        raise ValueError("Sample size exceeds the population")
    if sample_size == 0:
        return []
    # Across all N phases, each position occurs n times. Sorting by month and
    # time band spreads the draw while preserving inclusion probability n/N.
    phase = rng.randrange(population_size)
    return [(i * population_size + phase) // sample_size for i in range(sample_size)]


def draw(population, seed=SEED):
    rng = random.Random(seed)
    chosen, strata = [], []
    for (arm, group), block in population.groupby(["entry_arm", "group"], sort=True, observed=True):
        turns = {str(key): part for key, part in block.groupby("turn", sort=True, observed=True)}
        quota = allocate({turn: len(part) for turn, part in turns.items()}, budget(arm, group))
        for turn, part in turns.items():
            ordered = part.sort_values(["entry_month_utc", "local_time_band", "first_in_ms", "object_id"])
            n, total = quota[turn], len(ordered)
            stratum = f"{arm}/{group}/{turn}"
            record = {"stratum": stratum, "entry_arm": arm, "sample_group": group, "algorithm_turn": turn,
                      "population_size": total, "sample_size": n, "inclusion_probability": n / total}
            strata.append(record)
            selected = ordered.iloc[systematic(total, n, rng)].copy()
            for key in ("stratum", "population_size", "sample_size", "inclusion_probability"):
                selected[key] = record[key]
            chosen.append(selected)
    if not chosen:
        raise ValueError("No ledger entries were available")
    cases = pd.concat(chosen, ignore_index=True)
    order = list(range(len(cases)))
    rng.shuffle(order)
    cases = cases.iloc[order].reset_index(drop=True)
    cases.insert(0, "sample_id", [f"TC{i:03d}" for i in range(1, len(cases) + 1)])
    cases["seed"] = seed
    cases["sampling_method"] = METHOD
    cases["source_partition"] = "tracks_" + cases.source_day_utc.astype("string") + ".csv.gz"
    cases["source_bundle"] = cases.entry_month_utc + ".zip"
    cases["ledger_member"] = "vehicle_turns.csv.gz"
    cases = cases.rename(columns={"group": "sample_group", "turn": "algorithm_turn",
                                  "entry_arm": "algorithm_inlet", "exit_arm": "algorithm_outlet",
                                  "object_type": "algorithm_object_type"})
    return cases, pd.DataFrame(strata)


def counts(values):
    return dict(sorted(Counter(map(str, values)).items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/model_data")
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--source-ref", default="")
    args = parser.parse_args()
    population, hashes = load_population(args.data)
    cases, strata = draw(population)
    args.output.mkdir(parents=True, exist_ok=True)
    cases.to_csv(args.output / "sample_manifest.csv", index=False, lineterminator="\n")
    strata.to_csv(args.output / "strata.csv", index=False, lineterminator="\n")
    labelled = int(population.turn.isin(TURNS).sum())
    report = {
        "source_ref": args.source_ref, "monthly_zip_sha256": hashes,
        "seed": SEED, "method": METHOD, "population_entries": len(population),
        "population_classified_left_straight_right": labelled,
        "published_classification_coverage": labelled / len(population),
        "population_by_turn": counts(population.turn), "population_by_group": counts(population.group),
        "samples": len(cases), "by_inlet": counts(cases.algorithm_inlet),
        "by_turn": counts(cases.algorithm_turn), "by_group": counts(cases.sample_group),
        "by_utc_entry_month": counts(cases.entry_month_utc), "by_vienna_time_band": counts(cases.local_time_band),
        "unique_source_partitions": cases.source_partition.nunique(),
        "sample_manifest_sha256": file_sha(args.output / "sample_manifest.csv"),
    }
    write_json(args.output / "sampling.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

