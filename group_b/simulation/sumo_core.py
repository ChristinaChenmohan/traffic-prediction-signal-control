"""Shared SUMO scenario, timing, signal verification and queue measurements."""
import csv
import gzip
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "scene"
PREDICTIONS = ROOT / "results/forecast_may/validation_predictions.csv.gz"
ARMS = ("east", "west", "south", "north")
OPPOSITE = dict(east="west", west="east", north="south", south="north")
E = ET.SubElement


def xml(path, root):
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        w=csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def binary(name):
    packaged = Path(sys.prefix) / "Lib/site-packages/sumo"
    home = Path(os.environ.get("SUMO_HOME", packaged))
    executable = home / "bin" / (name + ".exe")
    if not executable.is_file():
        raise FileNotFoundError(f"Install requirements-sumo.txt or set SUMO_HOME: {executable}")
    return str(executable)


def relative_path(target, directory):
    try:
        return Path(os.path.relpath(target, directory)).as_posix()
    except ValueError:  # Different Windows drives
        return str(Path(target).resolve())


def run_tool(name, args, cwd):
    exe = binary(name)
    env = dict(os.environ, SUMO_HOME=relative_path(Path(exe).parents[1], cwd))
    result = subprocess.run([exe, *args], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (cwd / (name + ".log")).write_bytes(result.stdout)
    if result.returncode:
        raise RuntimeError(result.stdout.decode(errors="replace"))


def link_map(net):
    links={int(c.get("linkIndex")):c.get("from").removesuffix("_in")
           for c in ET.parse(net).findall(".//connection[@tl='J']")}
    if not (set(links) == set(range(4)) and set(links.values()) == set(ARMS)):
        raise ValueError('Check failed: set(links) == set(range(4)) and set(links.values()) == set(ARMS)')
    return links


def load_windows():
    """Freeze four observed counts and two forecasts per May validation origin."""
    windows = {}
    with gzip.open(PREDICTIONS, "rt", newline="") as source:
        for row in csv.DictReader(source):
            model = row["model"]
            if model not in ("rf", "xgb"):
                continue
            origin, arm = row["origin_timestamp_utc"], row["approach"]
            actual, predicted = float(row["actual"]), float(row["predicted"])
            if not origin.startswith("2025-05-") or arm not in ARMS or not actual.is_integer() or actual < 0 or not math.isfinite(predicted) or predicted < 0:
                raise ValueError(f"Invalid validation input at {origin}, {arm}")
            cell = windows.setdefault(origin, {}).setdefault(arm, {"actual": int(actual)})
            if cell["actual"] != actual or model in cell:
                raise ValueError(f"Conflicting observations for {origin}, {arm}, {model}")
            cell[model] = predicted
    for origin, arms in windows.items():
        if set(arms) != set(ARMS) or any(set(c) != {"actual","xgb","rf"} for c in arms.values()):
            raise ValueError(f"Incomplete validation window at {origin}")
    return windows


def routes(demand, seed, path):
    root=ET.Element("routes")
    E(root,"vType",id="car",vClass="passenger",sigma="0",speedFactor="1",speedDev="0")
    for arm in ARMS: E(root,"route",id=arm,edges=arm+"_in "+OPPOSITE[arm]+"_out")
    rng=random.Random(seed)
    vehicles={}
    for (w,a),n in sorted(demand.items()):
        for k in range(n):
            vehicles[f"{a}.{w}.{k}"]=(w*900+rng.randrange(900),a)
    for vid,(dep,a) in sorted(vehicles.items(),key=lambda v:(v[1][0],v[0])):
        E(root,"vehicle",id=vid,type="car",route=a,depart=str(dep),departSpeed="max")
    xml(path,root)
    return vehicles


def run_plan(mode,forecast,links,origins,seed,net,route,out):
    p=out/mode;p.mkdir(exist_ok=True)
    add=ET.Element("additional")
    logic=E(add,"tlLogic",id="J",type="static",programID=mode,offset="0")
    expected=[];plans=[]
    for w,t in enumerate(origins):
        east=40
        if forecast is not None:
            ew=max(forecast[w,a] for a in ("east","west"))
            ns=max(forecast[w,a] for a in ("north","south"))
            if ew+ns: east=max(20,min(60,math.floor(80*ew/(ns+ew)+.5)))
        north=80-east
        plans.append(dict(mode=mode,origin_utc=t,EW=east,NS=north))
        for cycle in range(10):
            for group,g,seconds in [(("east","west"),"G",east),(("east","west"),"y",3),((),"r",2),
                                     (("north","south"),"G",north),(("north","south"),"y",3),((),"r",2)]:
                state="".join(g if links[i] in group else "r" for i in range(4))
                phase=len(logic)
                E(logic,"phase",duration=str(seconds),state=state)
                expected.extend([(phase,state)]*seconds)
    E(add,"timedEvent",type="SaveTLSStates",source="J",dest="tls.xml")
    xml(p/"control.add.xml",add)
    conf=ET.Element("configuration")
    for group,opts in {
        "input":{"net-file":relative_path(net, p),"route-files":relative_path(route, p),"additional-files":"control.add.xml"},
        "time":{"begin":0,"end":3600,"step-length":1},
        "processing":{"time-to-teleport":-1},
        "random_number":{"seed":seed},
        "output":{"tripinfo-output":"trips.xml","tripinfo-output.write-unfinished":"true","fcd-output":"trajectories.xml.gz","precision":4},
    }.items():
        el=E(conf,group)
        for k,v in opts.items(): E(el,k,value=str(v))
    xml(p/"run.sumocfg",conf)
    run_tool("sumo",["-c","run.sumocfg","--no-step-log","true"],p)
    states=ET.parse(p/"tls.xml").findall("tlsState")
    if not (len(states) == len(expected) == 3600):
        raise ValueError('Check failed: len(states) == len(expected) == 3600')
    for i,(node,(phase,state)) in enumerate(zip(states,expected)):
        if not ((float(node.get('time')), node.get('programID'), int(node.get('phase')), node.get('state')) == (i, mode, phase, state)):
            raise ValueError("Check failed: (float(node.get('time')), node.get('programID'), int(node.get('phase')), node.get('state')) == (i, mode, phase, state)")
    return plans


def measure(mode,vehicles,out):
    p=out/mode
    trips={v.get("id"):v for v in ET.parse(p/"trips.xml").findall("tripinfo") if float(v.get("depart"))>=0}
    if not (set(trips) <= set(vehicles)):
        raise ValueError('Check failed: set(trips) <= set(vehicles)')
    active=sum(float(v.get("arrival"))<0 for v in trips.values())
    waiting=sum(float(v.get("waitingTime")) for v in trips.values())
    insertion=sum((float(trips[i].get("depart")) if i in trips else 3600)-dep for i,(dep,a) in vehicles.items())
    samples=[]
    with gzip.open(p/"trajectories.xml.gz","rb") as f:
        for _,el in ET.iterparse(f,events=["end"]):
            if el.tag!="timestep": continue
            sec=int(float(el.get("time")))
            if not (sec == len(samples)):
                raise ValueError('Check failed: sec == len(samples)')
            counts=dict.fromkeys(ARMS,0)
            for v in el.findall("vehicle"):
                lane=v.get("lane")
                if lane.endswith("_in_0") and float(v.get("speed"))<=.1:
                    counts[lane.removesuffix("_in_0")]+=1
            samples.append(dict(second=sec,**counts))
            el.clear()
    if not (len(samples) == 3600):
        raise ValueError('Check failed: len(samples) == 3600')
    table(p/"queues_by_second.csv",samples)
    queues=[]
    for a in ARMS:
        q=[r[a] for r in samples]
        queues.append(dict(mode=mode,approach=a,mean=statistics.mean(q),p95=sorted(q)[3419],maximum=max(q),at_last_step=q[-1]))
    n=len(vehicles)
    return dict(mode=mode,planned=n,completed=len(trips)-active,active=active,not_inserted=n-len(trips),
                stopped_seconds_per_planned=waiting/n,insertion_seconds_per_planned=insertion/n,
                combined_seconds_per_planned=(waiting+insertion)/n,verified_signal_steps=3600),queues



def replay_hour(origins, values, seed, net, out):
    out.mkdir(parents=True, exist_ok=True)
    demand = {(i,a): values[i][a]["actual"] for i in range(4) for a in ARMS}
    links = link_map(net)
    route = out/f"demand_seed{seed}.rou.xml"
    vehicles = routes(demand, seed, route)
    digest = hashlib.sha256(route.read_bytes()).hexdigest()
    table(out/"window_counts.csv", [dict(origin_utc=t, **{a:demand[i,a] for a in ARMS}) for i,t in enumerate(origins)])
    rows, queues, plans = [], [], []
    for mode in ("fixed","rf","xgb"):
        if hashlib.sha256(route.read_bytes()).hexdigest() != digest:
            raise ValueError("Shared route changed during the paired experiment")
        forecast = None if mode=="fixed" else {(i,a):values[i][a][mode] for i in range(4) for a in ARMS}
        plans.extend(run_plan(mode,forecast,links,origins,seed,net,route,out))
        row, measurements = measure(mode,vehicles,out)
        rows.append(row)
        queues.extend(measurements)
    return rows,queues,plans,digest
