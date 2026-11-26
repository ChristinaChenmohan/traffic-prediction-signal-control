"""Build a straight-traffic junction with one signalled crossing on each arm."""
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "simulation"))
import sumo_core as base

ARMS = base.ARMS
EW = {"east", "west"}
NS = {"north", "south"}
WALK_SPEED = 1.3
MIN_WALK = 7

def build(scene):
    scene.mkdir(parents=True, exist_ok=True)
    edges = ET.parse(base.SCENE / "edges.edg.xml").getroot()
    for edge in edges:
        edge.set("sidewalkWidth", "2.5")
    base.xml(scene / "edges.edg.xml", edges)
    conn = ET.parse(base.SCENE / "straight.con.xml").getroot()
    for turn in conn:
        turn.set("fromLane", "1")
        turn.set("toLane", "1")
    for arm in ARMS:
        ET.SubElement(conn, "crossing", node="J", edges=f"{arm}_in {arm}_out", width="4")
    base.xml(scene / "connections.con.xml", conn)
    import shutil
    shutil.copyfile(base.SCENE / "nodes.nod.xml", scene / "nodes.nod.xml")
    base.run_tool("netconvert", ["-n", "nodes.nod.xml", "-e", "edges.edg.xml", "-x", "connections.con.xml",
                                 "--no-turnarounds", "true", "-o", "junction.net.xml"], scene)
    net = ET.parse(scene / "junction.net.xml")
    movements = {}
    crossings = {}
    lanes = {}
    sidewalk = {}
    for arm in ARMS:
        lanes[arm] = [l.get("id") for l in net.findall(f".//edge[@id='{arm}_in']/lane") if l.get("allow") != "pedestrian"]
        for suffix in ("in", "out"):
            edge_id = f"{arm}_{suffix}"
            lane = net.find(f".//edge[@id='{edge_id}']/lane[@allow='pedestrian']")
            sidewalk[edge_id] = float(lane.get("length"))
    for c in net.findall(".//connection[@tl='J']"):
        idx = int(c.get("linkIndex"))
        origin, dest = c.get("from"), c.get("to")
        if origin.endswith("_in"):
            movements[idx] = ("car", origin.removesuffix("_in"))
        else:
            edge = net.find(f".//edge[@id='{dest}'][@function='crossing']")
            arm = edge.get("crossingEdges").split()[0].split("_")[0]
            lane = edge.find("lane")
            crossings[arm] = dict(edge=dest, length=float(lane.get("length")),
                                  endpoints=[list(map(float,s.split(","))) for s in (lane.get("shape").split()[0],lane.get("shape").split()[-1])])
            movements[idx] = ("ped", arm)
    if len(movements)!=8 or set(crossings)!=set(ARMS) or set(movements)!=set(range(8)):
        raise ValueError(f"Unexpected signal links: {movements}")
    scene_map = dict(links={i:{"kind":k,"arm":a} for i,(k,a) in sorted(movements.items())}, crossings=crossings,
                     vehicle_incoming_lanes=lanes, sidewalk_lengths=sidewalk,
                     clearance_s=math.ceil(max(c["length"] for c in crossings.values()) / WALK_SPEED)+4)
    (scene/"signal_map.json").write_text(json.dumps(scene_map,indent=2))
    return scene_map

if __name__=="__main__":
    print(build(HERE/"scene"))
