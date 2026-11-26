"""Replay the flagged paired runs and export vehicle positions and actual signals around each collision."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from audit_inputs import selection, write_rows
import pilot


def export(repo, out, cache):
    sys.path.insert(0, str(repo / "group_b/simulation"))
    import sumo_core as base

    scene = repo / "group_c/main_turns/scene"
    mapping = json.loads((scene / "signal_map.json").read_text())
    links = {
        v["arm"] + "." + v["move"]: i
        for i, v in enumerate(mapping["links"])
        if v["kind"] == "car"
    }
    hours = {h["start"]: h for h in selection(repo)["hours"]}
    with (out / "pairs.csv").open(newline="") as f:
        pairs = {(r["hour_utc"], int(r["seed"])): r["case"] for r in csv.DictReader(f)}
    with (out / "collision_events.csv").open(newline="") as f:
        events = list(csv.DictReader(f))
    rows = []
    cache.mkdir(parents=True, exist_ok=True)
    with ZipFile(out / "shared_demand.zip") as z:
        for ev in events:
            seed, mode, stamp, second = (
                int(ev["seed"]),
                ev["mode"],
                ev["hour_utc"],
                int(float(ev["second"])),
            )
            ids = {ev[k]: k for k in ["collider", "victim"]}
            with tempfile.TemporaryDirectory(dir=cache) as scratch:
                work = Path(scratch)
                for n in ["vehicles.rou.xml", "people.rou.xml"]:
                    (work / n).write_bytes(z.read(pairs[stamp, seed] + "/" + n))
                local_scene = work / "scene"
                local_scene.mkdir()
                shutil.copyfile(
                    scene / "junction.net.xml", local_scene / "junction.net.xml"
                )
                pilot.simulate(
                    mode,
                    work,
                    local_scene,
                    hours[stamp],
                    mapping,
                    base,
                    seed=seed,
                    strict_checks=False,
                    output_precision=12,
                )
                folder = work / mode
                repeated = ET.parse(folder / "collisions.xml").findall("collision")
                if not any(
                    float(c.get("time")) == second
                    and c.get("collider") == ev["collider"]
                    and c.get("victim") == ev["victim"]
                    for c in repeated
                ):
                    raise ValueError("Archived demand did not reproduce the collision")
                tls = ET.parse(folder / "tls.xml").findall("tlsState")
                routes = {
                    v.get("id"): v.get("route")
                    for v in ET.parse(work / "vehicles.rou.xml").findall("vehicle")
                }
                with gzip.open(folder / "trajectories.xml.gz", "rb") as f:
                    for _, step in ET.iterparse(f, events=["end"]):
                        if step.tag != "timestep":
                            continue
                        t = int(float(step.get("time")))
                        if abs(t - second) <= 3:
                            for v in step.findall("vehicle"):
                                vid = v.get("id")
                                if vid in ids:
                                    rt = routes[vid]
                                    rows.append(
                                        dict(
                                            hour_utc=stamp,
                                            seed=seed,
                                            mode=mode,
                                            collision_second=second,
                                            second=t,
                                            role=ids[vid],
                                            id=vid,
                                            route=rt,
                                            lane=v.get("lane"),
                                            speed_m_s=v.get("speed"),
                                            x_m=v.get("x"),
                                            y_m=v.get("y"),
                                            actual_signal=tls[t].get("state")[
                                                links[rt]
                                            ],
                                        )
                                    )
                        step.clear()
                        if t > second + 3:
                            break
    if len([r for r in rows if r["second"] == r["collision_second"]]) != 2 * len(
        events
    ):
        raise ValueError("Missing collision participants")
    fields = [
        "hour_utc",
        "seed",
        "mode",
        "collision_second",
        "second",
        "role",
        "id",
        "route",
        "lane",
        "speed_m_s",
        "x_m",
        "y_m",
        "actual_signal",
    ]
    write_rows(out / "collision_trace.csv", rows, fields)
    print(
        f"Reproduced {len(events)} SUMO collision records from the archived demands",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    export(a.repo.resolve(), a.out.resolve(), (a.cache or a.out).resolve())
