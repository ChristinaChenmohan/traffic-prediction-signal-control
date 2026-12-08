"""Build the new three-lane pilot and generate paired SUMO demand."""

from pathlib import Path
from zipfile import ZipFile
import json
import random
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .allocations import CYCLE_SECONDS, GREEN_BUDGET, feasible, training_allocations

ARMS = ("north", "east", "south", "west")
TURNS = ("left", "straight", "right")
YELLOW, ALL_RED = 3, 3
PED_WALK, PED_YELLOW = 10, 5
WINDOW = 900
NS = {"north", "south"}
EW = {"east", "west"}
CH = ("north_straight_right", "north_south_left", "east_west_straight_right", "east_west_left")


def xml(path, tree):
    ET.indent(tree)
    ET.ElementTree(tree).write(path, encoding="utf-8", xml_declaration=True)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dst(arm, turn):
    return ARMS[(ARMS.index(arm) + TURNS.index(turn) + 1) % 4]


def locate(name, root=None):
    from importlib.metadata import PackageNotFoundError, distribution
    import os

    binary = name + ".exe" if os.name == "nt" else name
    if root:
        candidates = (root / "sumo" / "bin" / binary, root / "bin" / binary)
        for path in candidates:
            if path.is_file():
                return str(path)
    try:
        wheel = distribution("eclipse-sumo")
    except PackageNotFoundError:
        wheel = None
    if wheel is not None:
        for folder in ("sumo/bin", "bin"):
            binary_path = wheel.locate_file(f"{folder}/{binary}")
            if binary_path.is_file():
                return str(binary_path)
    executable = shutil.which(name)
    if executable:
        return executable
    raise FileNotFoundError(f"Cannot find {name}. Install SUMO or give its location with --runtime.")


def make_network(directory, runtime):
    directory.mkdir(parents=True, exist_ok=True)
    n = ET.Element("nodes")
    ET.SubElement(n, "node", id="J", x="0", y="0", type="traffic_light")
    for a, (x, y) in zip(ARMS, [(0, 200), (200, 0), (0, -200), (-200, 0)]):
        ET.SubElement(n, "node", id=a, x=str(x), y=str(y), type="priority")
    edges, connections = ET.Element("edges"), ET.Element("connections")
    for a in ARMS:
        for side, first, last in (("in", a, "J"), ("out", "J", a)):
            ET.SubElement(
                edges,
                "edge",
                {
                    "id": f"{a}_{side}",
                    "from": first,
                    "to": last,
                    "numLanes": "3",
                    "speed": "13.89",
                    "sidewalkWidth": "2.4",
                },
            )
        for m, lane in zip(TURNS, ("3", "2", "1")):
            ET.SubElement(
                connections,
                "connection",
                {"from": f"{a}_in", "to": f"{dst(a,m)}_out", "fromLane": lane, "toLane": lane},
            )
        ET.SubElement(connections, "crossing", node="J", edges=f"{a}_in {a}_out", width="4")
    for name, content in (
        ("nodes.nod.xml", n),
        ("edges.edg.xml", edges),
        ("connections.con.xml", connections),
    ):
        xml(directory / name, content)
    path = directory / "junction.net.xml"
    args = [
        locate("netconvert", runtime),
        "-n",
        str(directory / "nodes.nod.xml"),
        "-e",
        str(directory / "edges.edg.xml"),
        "-x",
        str(directory / "connections.con.xml"),
        "--no-turnarounds",
        "true",
        "-o",
        str(path),
    ]
    job = subprocess.run(args, capture_output=True, text=True)
    if job.returncode:
        raise RuntimeError(job.stderr)
    net = ET.parse(path).getroot()
    info = {}
    zebras = {e.get("id"): e for e in net.findall("edge") if e.get("function") == "crossing"}
    for c in net.findall("connection"):
        if c.get("tl") != "J":
            continue
        i = int(c.get("linkIndex"))
        if c.get("from").endswith("_in"):
            a, out = c.get("from")[:-3], c.get("to")[:-4]
            m = next(t for t in TURNS if dst(a, t) == out)
            info[i] = {"kind": "car", "arm": a, "turn": m, "link": i}
        elif c.get("to") in zebras:
            e = zebras[c.get("to")]
            a = e.get("crossingEdges").split()[0].rsplit("_", 1)[0]
            lng = float(e.find("lane").get("length"))
            info[i] = {"kind": "person", "arm": a, "turn": None, "link": i, "length": lng}
    if set(info) != set(range(16)):
        raise ValueError(f"Unmapped traffic links: {info}")
    graph = {
        int(r.get("index")): r.get("foes")[::-1]
        for r in net.find("./junction[@id='J']").findall("request")
    }
    lists = {
        "links": [info[i] for i in range(16)],
        "foes": graph,
        "pedestrian_walk": PED_WALK,
        "pedestrian_yellow": PED_YELLOW,
        "pedestrian_clearance": 0,
        "cycle_seconds": CYCLE_SECONDS,
        "flexible_allocations": True,
    }
    save(directory / "signal_map.json", lists)
    return lists


def action_grid(mapping):
    pedestrian_time = mapping["pedestrian_walk"] + mapping["pedestrian_yellow"]
    remaining = mapping["cycle_seconds"] - 2 * pedestrian_time - 4 * (YELLOW + ALL_RED)
    if remaining != GREEN_BUDGET:
        raise ValueError("Unexpected vehicle green budget")
    return training_allocations()


def phases(mapping, values):
    if not feasible(values):
        raise ValueError(f"Invalid flexible allocation: {values}")
    phase_list = []
    links = mapping["links"]
    graph = mapping["foes"]
    red = "r" * len(links)

    def push(seconds, select, *, yield_right=False):
        active = [l["link"] for l in links if select(l)]
        for i in active:
            for j in active:
                if i != j and graph.get(i, graph.get(str(i), "0" * 16))[j] == "1":
                    raise ValueError(f"Conflicting concurrent greens: {links[i]} {links[j]}")
        states = ["r"] * len(links)
        for link in links:
            index = link["link"]
            if index in active:
                states[index] = "g" if yield_right and link["turn"] == "right" else "G"
        code = "".join(states)
        phase_list.append((seconds, code))
        return code

    def stop(code):
        phase_list.extend(((YELLOW, code.replace("G", "y").replace("g", "y")), (ALL_RED, red)))

    for (drives, walks), (main, left) in zip([(NS, EW), (EW, NS)], [values[:2], values[2:]]):
        through = lambda l: l["kind"] == "car" and l["arm"] in drives and l["turn"] == "straight"
        def walking(link):
            return link["kind"] == "person" and link["arm"] in walks

        push(mapping["pedestrian_walk"], lambda link: through(link) or walking(link))
        state = "".join("y" if walking(link) else "G" if through(link) else "r" for link in links)
        phase_list.append((mapping["pedestrian_yellow"], state))
        stop(
            push(
                main,
                lambda l: l["kind"] == "car"
                and l["arm"] in drives
                and l["turn"] in ("straight", "right"),
                yield_right=True,
            )
        )
        stop(push(left, lambda l: l["kind"] == "car" and l["arm"] in drives and l["turn"] == "left"))
    assert sum(t for t, _ in phase_list) == mapping["cycle_seconds"]
    return phase_list


def write_signal_programs(path, mapping, actions):
    additional = ET.Element("additional")
    for index, action in enumerate(actions):
        logic = ET.SubElement(additional, "tlLogic", id="J", type="static", programID=f"pilot_{index}", offset="0")
        for duration, state in phases(mapping, action):
            ET.SubElement(logic, "phase", duration=str(duration), state=state)
    xml(path, additional)


def spanning_data(forecasts, ped, *, all_hours=False):
    combined = forecasts.join(ped, how="inner")
    cols = [c for c in ped if c.endswith("_entries")]
    ready = combined.loc[combined.pedestrian_coverage_complete & combined[cols].notna().all(axis=1)]
    all_blocks = {}
    for t in ready.index:
        local = t.tz_convert("Europe/Vienna")
        if local.minute != 0 or (not all_hours and not 7 <= local.hour <= 18):
            continue
        idx = pd.date_range(t, periods=4, freq="15min")
        if idx.isin(ready.index).all() and idx[0].month == idx[-1].month:
            all_blocks.setdefault(t.month, []).append(t)
    return combined, all_blocks


def make_demand(output, episodes, v2, features):
    records = {}
    for month in sorted({e["origin"].month for e in episodes}):
        with ZipFile(v2 / f"2025-{month:02d}.zip") as bundle:
            with bundle.open("vehicle_turns.csv.gz") as stream:
                rows = pd.read_csv(
                    stream,
                    compression="gzip",
                    usecols=["entry_arm", "turn", "first_in_ms", "object_id"],
                )
        rows = rows[rows.turn.isin(TURNS)].sort_values("first_in_ms")
        records[month] = rows, rows.first_in_ms.to_numpy()
    for e in episodes:
        t0 = e["origin"]
        begin = t0.value // 1_000_000
        end = begin + 4 * WINDOW * 1000
        rows, stamps = records[t0.month]
        first, last = stamps.searchsorted([begin, end])
        rows = rows.iloc[first:last]
        people_counts = features.loc[
            pd.date_range(t0, periods=4, freq="15min"),
            [f"{a}_pedestrian_crosswalk_entries" for a in ARMS],
        ].astype(int)
        root = ET.Element("routes")
        ET.SubElement(
            root,
            "vType",
            id="car",
            accel="2.6",
            decel="4.5",
            length="4.6",
            minGap="2.5",
            tau="1.0",
            maxSpeed="13.89",
            sigma="0.3",
            speedFactor="1.0",
        )
        ET.SubElement(
            root, "vType", id="walker", vClass="pedestrian", maxSpeed="1.25", speedFactor="1.0"
        )
        for a in ARMS:
            for m in TURNS:
                ET.SubElement(root, "route", id=f"{a}.{m}", edges=f"{a}_in {dst(a,m)}_out")
        actors = []
        for r in rows.itertuples(index=False):
            depart = (r.first_in_ms - begin) / 1000
            actor = ET.Element(
                "vehicle",
                id=f"{r.entry_arm}.{r.object_id}",
                type="car",
                route=f"{r.entry_arm}.{r.turn}",
                depart=f"{depart:.3f}",
                departLane={"left": "3", "straight": "2", "right": "1"}[r.turn],
                departSpeed="max",
            )
            actors.append((depart, actor))
        rng = random.Random(e["seed"])
        for bin_i, counts in enumerate(people_counts.itertuples(index=False, name=None)):
            for a, n in zip(ARMS, counts):
                # Sidewalk along the preceding and following legs leads across arm a.
                # A same-arm in-to-out walk uses the marked crossing near the stop line.
                for j in range(n):
                    depart = bin_i * WINDOW + (j + rng.random()) * WINDOW / n
                    goes_in = ((j + bin_i) % 2) == 0
                    o, dest = (f"{a}_in", f"{a}_out") if goes_in else (f"{a}_out", f"{a}_in")
                    start = "-9" if goes_in else "5"
                    finish = "5" if goes_in else "-9"
                    actor = ET.Element(
                        "person",
                        id=f"P.{a}.{bin_i}.{j}",
                        type="walker",
                        depart=f"{depart:.3f}",
                        departPos=start,
                    )
                    ET.SubElement(actor, "walk", {"from": o, "to": dest, "arrivalPos": finish})
                    actors.append((depart, actor))
        for _, actor in sorted(actors, key=lambda x: x[0]):
            root.append(actor)
        xml(output / f"{e['key']}.rou.xml", root)
        e["car_counts"] = np.histogram(
            (rows.first_in_ms - begin) / 1000, bins=[i * WINDOW for i in range(5)]
        )[0].tolist()
        e["ped_counts"] = people_counts.sum(axis=1).tolist()
