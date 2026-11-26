"""Run the frozen May scenarios with common arrivals, destinations and signal logic."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

from audit_inputs import selection, write_rows
import pilot

INPUTS = ["vehicles.rou.xml", "people.rou.xml"]
MODES = ["fixed", "rf", "xgb"]


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def exclude_known(hour, seed, folder, cells, base):
    """Counts refer to measured IDs. Select that many synthetic IDs in precisely the same inlet/quarter."""
    adjusted = copy.deepcopy(hour)
    xml = ET.parse(folder / INPUTS[0]).getroot()
    vehicles = xml.findall("vehicle")
    removed = []
    for c in cells:
        n = int(c["confirmed_slip"])
        if not n:
            continue
        w, a = int(c["window"]), c["arm"]
        eligible = [v for v in vehicles if v.get("id").startswith(f"{a}.{w}.")]
        rng = random.Random(f"main-turns-bypass/{seed}/{c['origin_utc']}/{a}")
        for v in rng.sample(eligible, n):
            removed.append(v.get("id"))
            xml.remove(v)
        adjusted["vehicles"][w][a]["actual"] -= n
    if removed:
        base.xml(folder / INPUTS[0], xml)
    return adjusted, removed


def run_case(repo, cache, hour, seed, cells, old_hashes, signature, reference=False):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / "group_b/pedestrian"))
    import ped_run
    from ped_scene import base

    start = hour["start"]
    case = start[:16].replace(" ", "T").replace(":", "") + "Z/" + str(seed)
    key = hashlib.sha256(
        json.dumps(
            [signature, hour, seed, cells, old_hashes, reference], sort_keys=True
        ).encode()
    ).hexdigest()
    record = cache / (key + ".json")
    archive = cache / (key + ".zip")
    if record.exists() and archive.exists():
        return record
    source = repo / "group_c/main_turns"
    scene = source / "scene"
    mapping = json.loads((scene / "signal_map.json").read_text())
    policy = json.loads((source / "training/routing_policy.json").read_text())
    old_mapping = json.loads(
        (repo / "group_b/pedestrian/scene/signal_map.json").read_text()
    )
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        work = Path(scratch)
        original = work / "original"
        original.mkdir()
        ped_run.demand(hour, seed, old_mapping, original)
        if [pilot.sha(original / n) for n in INPUTS] != old_hashes:
            raise ValueError(f"Original B arrivals or pedestrians changed at {case}")
        traffic, removed = exclude_known(hour, seed, original, cells, base)
        demand_dir = work / "demand"
        pilot.demand(original, demand_dir, scene, policy, traffic, base, seed=seed)
        hashes = [pilot.sha(demand_dir / n) for n in INPUTS]
        if hashes[1] != old_hashes[1]:
            raise ValueError("Pedestrian demand changed")
        moves = read_csv(demand_dir / "planned_turns.csv")
        if any(
            sum(int(r[m]) for m in pilot.MOVES) != int(r["vehicles"]) for r in moves
        ):
            raise ValueError("Route conservation")
        routes = ET.parse(demand_dir / INPUTS[0]).findall("route")
        if {r.get("edges") for r in routes} != {
            f"{a}_in {pilot.destination(a, m)}_out"
            for a in pilot.ARMS
            for m in pilot.MOVES
        }:
            raise ValueError("Unexpected routing edge")
        runs, directions, plans, flags = [], [], [], []
        for mode in MODES:
            row, schedule = pilot.simulate(
                mode,
                demand_dir,
                scene,
                traffic,
                mapping,
                base,
                seed=seed,
                strict_checks=reference,
            )
            folder = demand_dir / mode
            if hashes != [pilot.sha(demand_dir / n) for n in INPUTS]:
                raise ValueError("Shared demand changed across controllers")
            meta = dict(group=hour["group"], hour_utc=start, seed=seed, mode=mode)
            checks = json.loads((folder / "checks.json").read_text())
            v = read_csv(folder / "vehicle_events.csv")
            people = read_csv(folder / "pedestrian_events.csv")
            if len(v) != row["cars"] or len(people) != row["persons"]:
                raise ValueError("Cohort mismatch in measurement")
            total = sum(int(float(a["total_wait_s"])) for a in v)
            total_ped = sum(int(a["curb_wait_s"]) for a in people)
            if (
                total_ped != checks["waiting_area_person_seconds"]
                or abs(total / len(v) - row["car_wait_s"]) > 1e-10
            ):
                raise ValueError("Waiting-time reconciliation failed")
            runs.append(
                dict(
                    **(meta | row),
                    car_wait_total_s=total,
                    ped_wait_total_s=total_ped,
                    not_inserted=len(v) - row["cars_inserted"],
                    scheduled_slip_vehicles=0,
                    excluded_confirmed_slip=len(removed),
                    body_overlap_samples=len(checks["car_body_on_occupied_crossing"]),
                    fcd_stop_abs_difference_s=checks["FCD_absolute_stop_difference_s"],
                    vehicles_sha256=hashes[0],
                    people_sha256=hashes[1],
                )
            )
            for item in read_csv(folder / "directions.csv"):
                cars = [c for c in v if c["arm"] == item["arm"]]
                people_arm = [p for p in people if p["arm"] == item["arm"]]
                inserted_s = sum(int(c["insertion_s"]) for c in cars)
                directions.append(
                    dict(
                        **meta,
                        **item,
                        mean_awaiting_insertion=inserted_s / 3600,
                        cars_not_inserted=sum(not c["depart_observed"] for c in cars),
                        cars_completed=sum(int(c["arrived"]) for c in cars),
                        pedestrian_wait_total_s=sum(
                            int(p["curb_wait_s"]) for p in people_arm
                        ),
                        car_wait_total_s=sum(
                            int(float(c["total_wait_s"])) for c in cars
                        ),
                    )
                )
            plans.extend(schedule)
            for name in (
                "red_car_entries",
                "red_ped_entries",
                "occupied_crossing_with_conflicting_release",
                "car_body_on_occupied_crossing",
            ):
                flags.extend(
                    dict(**meta, check=name, detail=json.dumps(s)) for s in checks[name]
                )
            if checks["collisions"]:
                flags.extend(
                    dict(**meta, check="collision", detail=json.dumps(n.attrib))
                    for n in ET.parse(folder / "collisions.xml").findall("collision")
                )
        with zipfile.ZipFile(
            work / "demand.zip", "w", compression=zipfile.ZIP_DEFLATED
        ) as z:
            for n in INPUTS:
                z.write(demand_dir / n, f"{case}/{n}")
        os.replace(work / "demand.zip", archive)
        result = dict(
            case=case,
            archive=archive.name,
            runs=runs,
            directions=directions,
            plans=plans,
            moves=moves,
            flags=flags,
            removed=removed,
            original_B_hashes=old_hashes,
        )
        (work / "result.json").write_text(
            json.dumps(result, allow_nan=False), encoding="utf8"
        )
        os.replace(work / "result.json", record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["pilot", "batch"])
    for n in ["repo", "out", "cache"]:
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    repo, out, cache = (getattr(args, n).resolve() for n in ["repo", "out", "cache"])
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo / "group_b/simulation"))
    import sumo_core

    shared = Path(pilot.__file__).parent
    sources = [
        Path(__file__),
        shared / "pilot.py",
        shared / "calibrate.py",
        shared / "verify_sumo.py",
        Path(sumo_core.__file__),
        repo / "group_b/pedestrian/ped_run.py",
        repo / "group_b/pedestrian/ped_scene.py",
        repo / "group_b/pedestrian/scene/signal_map.json",
        repo / "group_c/main_turns/scene/junction.net.xml",
        repo / "group_c/main_turns/scene/signal_map.json",
        repo / "group_c/main_turns/training/routing_policy.json",
        repo / "group_c/main_turns/training/turn_shares.csv",
        Path(sumo_core.binary("sumo")),
    ]
    signature = [pilot.sha(src) for src in sources]
    frozen = selection(repo)
    if args.stage == "pilot":
        original = repo / "group_b/pedestrian/pilot"
        ref = repo / "group_c/main_turns/pilot"
        h = json.loads((original / "window_inputs.json").read_text())
        record = run_case(
            repo,
            cache,
            h,
            42,
            [],
            [pilot.sha(original / n) for n in INPUTS],
            signature,
            True,
        )
        result = json.loads(record.read_text())
        prior = {r["mode"]: r for r in read_csv(ref / "results.csv")}
        for row in result["runs"]:
            r = prior[row["mode"]]
            for col in [
                "car_wait_s",
                "ped_wait_s",
                "cars_inserted",
                "cars_arrived",
                "ped_cleared",
            ]:
                if abs(float(row[col]) - float(r[col])) > 1e-10:
                    raise ValueError("May 1 reference changed")
            if (
                row["vehicles_sha256"] != r["vehicle_sha256"]
                or row["people_sha256"] != r["pedestrian_sha256"]
            ):
                raise ValueError("May 1 routes changed")
        (out / "pilot_regression.json").write_text(
            json.dumps(result["runs"], indent=2), encoding="utf8"
        )
        print("May 1 reference reproduced for all three controllers", flush=True)
        return
    cells = read_csv(out / "input_audit.csv")
    before = {
        (r["hour_utc"], int(r["seed"])): [r["vehicles_sha256"], r["people_sha256"]]
        for r in read_csv(repo / "group_b/pedestrian/batch/runs.csv")
        if r["mode"] == "fixed"
    }
    tasks = []
    for h in frozen["hours"]:
        audit = [c for c in cells if c["hour_utc"] == h["start"]]
        if len(audit) != 16 or len({(c["window"], c["arm"]) for c in audit}) != 16:
            raise ValueError("Incomplete input audit")
        for s in frozen["seeds"]:
            tasks.append((repo, cache, h, s, audit, before[h["start"], s], signature))
    completed = []
    failures = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(run_case, *t): (t[2]["start"], t[3]) for t in tasks}
        for i, j in enumerate(as_completed(jobs), 1):
            try:
                completed.append(j.result())
            except Exception as exc:
                failures.append((jobs[j], str(exc)))
                print("Incomplete matched cohort", jobs[j], exc, flush=True)
            if i == 1 or i % 10 == 0:
                print(f"Verified paired hour/seeds {len(completed)}/120", flush=True)
    if failures:
        raise ValueError(f"{len(failures)} incomplete matched cohorts. First: {failures[0]}")
    results = sorted(
        (json.loads(f.read_text()) for f in completed), key=lambda f: f["case"]
    )
    if len(results) != 120 or len({r["case"] for r in results}) != 120:
        raise ValueError("Incomplete paired design")
    for name in ["runs", "directions", "flags"]:
        rows = [v for r in results for v in r[name]]
        fields = (
            ["group", "hour_utc", "seed", "mode", "check", "detail"]
            if name == "flags"
            else None
        )
        write_rows(out / (name + ".csv"), rows, fields)
    with zipfile.ZipFile(
        out / "shared_demand.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as shared_zip:
        for r in results:
            with zipfile.ZipFile(cache / r["archive"]) as z:
                for n in z.namelist():
                    shared_zip.writestr(n, z.read(n))
    for key, name in [("moves", "turns"), ("plans", "plans")]:
        rows = []
        for r in results:
            if r["runs"][0]["seed"] == 42:
                rows.extend(
                    dict(hour_utc=r["runs"][0]["hour_utc"], **v) for v in r[key]
                )
        write_rows(out / (name + ".csv"), rows)
    write_rows(
        out / "pairs.csv",
        [
            dict(
                case=r["case"],
                hour_utc=r["runs"][0]["hour_utc"],
                seed=r["runs"][0]["seed"],
                original_B_vehicles_sha256=r["original_B_hashes"][0],
                people_sha256=r["original_B_hashes"][1],
                turned_vehicles_sha256=r["runs"][0]["vehicles_sha256"],
                excluded_synthetic_ids="|".join(r["removed"]),
            )
            for r in results
        ],
    )

    def source_name(f):
        if f == Path(sumo_core.binary("sumo")):
            return "SUMO executable"
        if f.is_relative_to(repo):
            return f.relative_to(repo).as_posix()
        return "group_c/main_turns/" + f.relative_to(shared.parent).as_posix()

    provenance = dict(
        seeds=frozen["seeds"],
        selection_sha256=pilot.sha(repo / "group_b/pedestrian/batch/selection.json"),
        hours=12,
        paired_cohorts=120,
        runs=360,
        hashes={source_name(f): s for f, s in zip(sources, signature)},
    )
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
