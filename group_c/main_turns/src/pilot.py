"""Build the main-junction network and run the three paired May 1 signal policies."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
import xml.etree.ElementTree as ET

import pandas as pd
from calibrate import ARMS, MOVES, calendar


MODES = ("fixed", "rf", "xgb")
EW = {"east", "west"}
NS = {"north", "south"}
SEED = 42
YELLOW = 3
ALL_RED = 3
WALK = 7
CYCLE = 90


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def destination(arm, move):
    return ARMS[(ARMS.index(arm) + {"left": 1, "straight": 2, "right": 3}[move]) % 4]


def signal_map(net):
    root = ET.parse(net)
    links = {}
    crossings = {}
    lanes = {}
    for arm in ARMS:
        lanes[arm] = [
            l.get("id")
            for l in root.findall(f".//edge[@id='{arm}_in']/lane")
            if l.get("allow") != "pedestrian"
        ]
    for c in root.findall(".//connection[@tl='J']"):
        origin, dest = c.get("from"), c.get("to")
        idx = int(c.get("linkIndex"))
        if origin.endswith("_in"):
            arm = origin[:-3]
            move = {"l": "left", "r": "right", "s": "straight"}[c.get("dir")]
            if dest != destination(arm, move) + "_out":
                raise ValueError(f"Wrong geometry for {arm} {move}")
            link = dict(
                kind="car", arm=arm, move=move, out_arm=dest[:-4], via=c.get("via")
            )
        else:
            e = root.find(f".//edge[@id='{dest}'][@function='crossing']")
            arm = e.get("crossingEdges").split()[0].split("_")[0]
            lane = e.find("lane")
            points = [list(map(float, s.split(","))) for s in lane.get("shape").split()]
            crossings[arm] = dict(
                edge=dest,
                length=float(lane.get("length")),
                endpoints=[points[0], points[-1]],
            )
            link = dict(kind="ped", arm=arm)
        if idx in links:
            raise ValueError("Unexpected shared link")
        links[idx] = link
    if len(links) != 16 or set(links) != set(range(16)) or len(crossings) != 4:
        raise ValueError("Unexpected connection map")
    j = root.find(".//junction[@id='J']")
    return dict(
        links=[links[i] for i in range(len(links))],
        crossings=crossings,
        incoming=lanes,
        center=[float(j.get("x")), float(j.get("y"))],
        ped_clear=math.ceil(max(c["length"] for c in crossings.values()) / 1.3) + 4,
    )


def vehicle_phases(links, arms, green, *, yield_left):
    active = [v["kind"] == "car" and v["arm"] in arms for v in links]
    state = "".join(
        ("g" if yield_left and v["move"] == "left" else "G") if on else "r"
        for v, on in zip(links, active)
    )
    return [
        (green, state),
        (YELLOW, "".join("y" if on else "r" for on in active)),
        (ALL_RED, "r" * len(links)),
    ]


def pedestrian_phases(mapping):
    links = mapping["links"]
    return [
        (WALK, "".join("G" if v["kind"] == "ped" else "r" for v in links)),
        (mapping["ped_clear"], "r" * len(links)),
    ]


def motor_budget(mapping):
    # Includes the additional yellow and all-red between the west and east greens.
    return CYCLE - WALK - mapping["ped_clear"] - 2 * (YELLOW + ALL_RED)


def split_green_times(mapping, ew_budget):
    counts = mapping["east_west_training_entries"]
    available = ew_budget - YELLOW - ALL_RED
    east = math.floor(available * counts["east"] / sum(counts.values()) + 0.5)
    west = available - east
    if min(west, east) <= 0:
        raise ValueError("The east-west allocation must serve both approaches")
    return west, east


def phases(mapping, west, east, ns):
    seq = (
        vehicle_phases(mapping["links"], {"west"}, west, yield_left=False)
        + vehicle_phases(mapping["links"], {"east"}, east, yield_left=False)
        + vehicle_phases(mapping["links"], NS, ns, yield_left=True)
        + pedestrian_phases(mapping)
    )
    if sum(s for s, _ in seq) != CYCLE or any(s <= 0 for s, _ in seq):
        raise ValueError("Cycle budget")
    return seq


def build_scene(repo, scene, base, training_shares):
    scene.mkdir(parents=True, exist_ok=True)
    source = repo / "group_b/pedestrian/scene"
    for name in ["edges.edg.xml", "nodes.nod.xml"]:
        shutil.copyfile(source / name, scene / name)
    original = ET.parse(source / "connections.con.xml").getroot()
    conn = ET.Element("connections")
    for arm in ARMS:
        for m in MOVES:
            ET.SubElement(
                conn,
                "connection",
                {
                    "from": arm + "_in",
                    "to": destination(arm, m) + "_out",
                    "fromLane": "1",
                    "toLane": "1",
                },
            )
    conn.extend(original.findall("crossing"))
    base.xml(scene / "connections.con.xml", conn)
    args = [
        "-n",
        "nodes.nod.xml",
        "-e",
        "edges.edg.xml",
        "-x",
        "connections.con.xml",
        "--no-turnarounds",
        "true",
        "-o",
        "junction.net.xml",
    ]
    base.run_tool("netconvert", args, scene)
    net = scene / "junction.net.xml"
    mapping = signal_map(net)
    tll = ET.Element("tlLogics")
    logic = ET.SubElement(
        tll, "tlLogic", id="J", type="static", programID="0", offset="0"
    )
    # netconvert uses these movement priorities when building internal waiting lanes.
    # Preserve that geometry for the matched comparison, then install the operating program below.
    fixed_axis = motor_budget(mapping) // 2
    priorities = (vehicle_phases(mapping["links"], EW, fixed_axis, yield_left=True)
                  + vehicle_phases(mapping["links"], NS, motor_budget(mapping) - fixed_axis, yield_left=True)
                  + pedestrian_phases(mapping))
    for seconds, state in priorities:
        ET.SubElement(logic, "phase", duration=str(seconds), state=state)
    base.xml(scene / "priority.tll.xml", tll)
    base.run_tool("netconvert", args + ["-i", "priority.tll.xml"], scene)
    if signal_map(net) != mapping:
        raise ValueError("Signal map changed during right-of-way compilation")
    # Check priority against each conflicting, opposing protected car link using junction request rows.
    compiled = ET.parse(net)
    rows = {
        int(v.get("index")): v
        for v in compiled.findall(".//junction[@id='J']/request")
    }
    if len(rows) != 16:
        raise ValueError("Unexpected request matrix")
    yields = []
    for i, l in enumerate(mapping["links"]):
        if l["kind"] != "car" or l["move"] != "left":
            continue
        opposite = ARMS[(ARMS.index(l["arm"]) + 2) % 4]
        for k, q in enumerate(mapping["links"]):
            if q["kind"] != "car" or q["arm"] != opposite or q["move"] == "left":
                continue
            if rows[i].get("foes")[::-1][k] == "1":
                if rows[i].get("response")[::-1][k] != "1":
                    raise ValueError(f"Left turn {i} does not yield to {k}")
                yields.append([i, k])
    if len(yields) < 4:
        raise ValueError("Missing oncoming priority relationships")
    mapping["verified_yield_pairs"] = yields
    shares = pd.read_csv(training_shares)
    counts = shares.loc[shares.stratification.eq("pooled") & shares.in_arm.isin(EW)]
    if len(counts) != 2 or set(counts.in_arm) != EW or (counts.B_entries <= 0).any():
        raise ValueError("The training turn-share table must have one positive total per east/west approach")
    mapping["east_west_training_entries"] = {r.in_arm: int(r.B_entries) for r in counts.itertuples()}
    mapping["operating_policy"] = "west_then_east"
    west, east = split_green_times(mapping, fixed_axis)
    default = compiled.find("./tlLogic[@id='J'][@programID='0']")
    default[:] = [
        ET.Element("phase", duration=str(t), state=s)
        for t, s in phases(mapping, west, east, motor_budget(mapping) - fixed_axis)
    ]
    ET.indent(compiled, space="    ")
    compiled.write(net, encoding="utf-8", xml_declaration=True)
    (scene / "signal_map.json").write_text(json.dumps(mapping, indent=2))
    return mapping


def apportioned(p, n):
    expected = {m: n * p[m] for m in MOVES}
    counts = {m: math.floor(expected[m]) for m in MOVES}
    for m in sorted(MOVES, key=lambda m: expected[m] - counts[m], reverse=True)[
        : n - sum(counts.values())
    ]:
        counts[m] += 1
    if sum(counts.values()) != n:
        raise ValueError("Integer split failed")
    return counts


def demand(source, pilot, scene, policy, hour, base, *, seed=SEED):
    pilot.mkdir(parents=True, exist_ok=True)
    local = calendar(pd.to_datetime(hour["origins"], utc=True), policy["peak_slots"])
    old = ET.parse(source / "vehicles.rou.xml").getroot()
    root = ET.Element("routes")
    root.append(old.find("vType"))
    vehicles = old.findall("vehicle")
    info = {}
    turn_rows = []
    for a in ARMS:
        for m in MOVES:
            ET.SubElement(
                root, "route", id=f"{a}.{m}", edges=f"{a}_in {destination(a, m)}_out"
            )
        fit = policy["arms"][a]
        for w, stamp in enumerate(hour["origins"]):
            vehicle_ids = [
                v.get("id") for v in vehicles if v.get("id").startswith(f"{a}.{w}.")
            ]
            n = len(vehicle_ids)
            if n != hour["vehicles"][w][a]["actual"]:
                raise ValueError("Observed demand mismatch")
            d = local.iloc[w]
            model = fit["model"]
            key = {
                "pooled": "all",
                "day_type": d.day_type,
                "peak_clock": d.peak_clock,
                "both": d.day_type + "|" + d.peak_clock,
            }[model]
            p = fit["rates"][key]
            counts = apportioned(p, n)
            rng = random.Random(f"main-turns-v1/{seed}/{stamp}/{a}")
            rng.shuffle(vehicle_ids)
            sequence = [m for m in MOVES for _ in range(counts[m])]
            for vid, m in zip(vehicle_ids, sequence):
                info[vid] = (a, m)
            turn_rows.append(
                dict(
                    origin_utc=stamp,
                    arm=a,
                    day_type=d.day_type,
                    peak_clock=d.peak_clock,
                    model=model,
                    vehicles=n,
                    **counts,
                    **{f"p_{m}": p[m] for m in MOVES},
                )
            )
    for v in vehicles:
        a, m = info[v.get("id")]
        v.set("route", f"{a}.{m}")
        root.append(v)
    base.xml(pilot / "vehicles.rou.xml", root)
    shutil.copyfile(source / "people.rou.xml", pilot / "people.rou.xml")
    base.table(pilot / "planned_turns.csv", turn_rows)
    old_veh = ET.parse(source / "vehicles.rou.xml").findall("vehicle")
    if [{k: v for k, v in t.attrib.items() if k != "route"} for t in old_veh] != [
        {k: v for k, v in t.attrib.items() if k != "route"} for t in vehicles
    ]:
        raise ValueError("Changed May pilot cohort or departures")
    net = ET.parse(scene / "junction.net.xml")
    for p in ET.parse(pilot / "people.rou.xml").findall("person"):
        walk = p.find("walk")
        for attr, val in [("from", p.get("departPos")), ("to", walk.get("arrivalPos"))]:
            edge = walk.get(attr)
            length = float(
                net.find(f".//edge[@id='{edge}']/lane[@allow='pedestrian']").get(
                    "length"
                )
            )
            if not 0 <= float(val) <= length:
                raise ValueError(
                    f"Invalid existing pedestrian position {p.get('id')} {length}"
                )


def simulate(mode, pilot, scene, hour, mapping, base, *, seed=SEED, strict_checks=True, output_precision=12):
    from verify_sumo import measure

    path = pilot / mode
    path.mkdir(exist_ok=True)
    add = ET.Element("additional")
    logic = ET.SubElement(
        add, "tlLogic", id="J", programID=mode, offset="0", type="static"
    )
    budget = motor_budget(mapping)
    plans = []
    expected = []
    for i, flow in enumerate(hour["vehicles"]):
        ew = budget // 2
        if mode != "fixed":
            east_west = max(flow[a][mode] for a in EW)
            north_south = max(flow[a][mode] for a in NS)
            ew = max(
                20,
                min(
                    budget - 20,
                    math.floor(budget * east_west / (east_west + north_south) + 0.5),
                ),
            )
        west, east = split_green_times(mapping, ew)
        ns = budget - ew
        quarter_phases = phases(mapping, west, east, ns)
        plans.append(
            dict(
                mode=mode,
                origin_utc=hour["origins"][i],
                ew_budget_s=ew,
                west_green_s=west,
                east_green_s=east,
                ew_green_s=west + east,
                ew_switch_s=YELLOW + ALL_RED,
                ns_green_s=ns,
                ped_walk_s=WALK,
                ped_clear_s=mapping["ped_clear"],
            )
        )
        for _ in range(10):
            for duration, state in quarter_phases:
                phase = len(logic)
                ET.SubElement(logic, "phase", duration=str(duration), state=state)
                expected.extend([(phase, state)] * duration)
    ET.SubElement(add, "timedEvent", type="SaveTLSStates", source="J", dest="tls.xml")
    base.xml(path / "control.add.xml", add)
    config = ET.Element("configuration")
    params = dict(
        input={
            "net-file": base.relative_path(scene / "junction.net.xml", path),
            "route-files": "../vehicles.rou.xml,../people.rou.xml",
            "additional-files": "control.add.xml",
        },
        time={"begin": 0, "end": 3600, "step-length": 1},
        random_number={"seed": seed},
        processing={
            "time-to-teleport": -1,
            "pedestrian.striping.jamtime": 10000,
            "pedestrian.striping.dawdling": 0,
            "collision.check-junctions": "true",
            "collision.action": "warn",
        },
        output={
            "tripinfo-output": "trips.xml",
            "tripinfo-output.write-unfinished": "true",
            "fcd-output": "trajectories.xml.gz",
            "precision": output_precision,
            "collision-output": "collisions.xml",
        },
    )
    for group, entries in params.items():
        elt = ET.SubElement(config, group)
        for k, v in entries.items():
            ET.SubElement(elt, k, value=str(v))
    base.xml(path / "run.sumocfg", config)
    base.run_tool(
        "sumo",
        [
            "-c",
            "run.sumocfg",
            "--no-step-log",
            "true",
            "--duration-log.disable",
            "true",
        ],
        path,
    )
    row = measure(mode, pilot, scene, mapping, expected, base, strict_checks=strict_checks)
    return row, plans


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["repo", "policy", "out"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    repo = args.repo.resolve()
    out = args.out.resolve()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / "group_b/simulation"))
    import sumo_core as base

    source = repo / "group_b/pedestrian/pilot"
    hour = json.loads((source / "window_inputs.json").read_text())
    if hour["start"] != "2025-05-01 07:45:00+00:00":
        raise ValueError("Unexpected pilot hour")
    attribution = json.loads((out / "pilot_input_audit/check.json").read_text())
    demand_count = sum(v["actual"] for flow in hour["vehicles"] for v in flow.values())
    if (
        attribution["origins"] != hour["origins"]
        or attribution["B_entries"] != demand_count
    ):
        raise ValueError(
            "Observed first-inlet audit does not match the requested cohort"
        )
    if attribution["classification"].get("entry_on_confirmed_slip", 0):
        raise ValueError(
            "This cohort contains a confirmed slip first-inlet; remove it from main demand"
        )
    policy = json.loads(args.policy.read_text())
    scene = out / "scene"
    pilot = out / "pilot"
    mapping = build_scene(repo, scene, base, args.policy.parent / "turn_shares.csv")
    demand(source, pilot, scene, policy, hour, base)
    frozen = [sha(pilot / name) for name in ["vehicles.rou.xml", "people.rou.xml"]]
    rows = []
    plans = []
    for mode in MODES:
        row, chosen = simulate(mode, pilot, scene, hour, mapping, base)
        if frozen != [
            sha(pilot / name) for name in ["vehicles.rou.xml", "people.rou.xml"]
        ]:
            raise ValueError("Paired demand changed")
        row.update(vehicle_sha256=frozen[0], pedestrian_sha256=frozen[1])
        rows.append(row)
        plans.extend(chosen)
        print(mode, row, flush=True)
    base.table(pilot / "results.csv", rows)
    base.table(pilot / "plans.csv", plans)


if __name__ == "__main__":
    main()
