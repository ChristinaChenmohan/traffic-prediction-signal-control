"""Check an original B straight replay or a C main-junction template against SUMO."""
import argparse
import gzip
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main_junction import check_scope


def verify(source, preview, *, original_scene=False):
    scene = bpy.context.scene
    agents = bpy.data.collections["SUMO agents"].objects
    lamps = bpy.data.collections["Actual signal links"].objects
    if not original_scene:
        check_scope()
    cars = {v.get("id") for v in ET.parse(source.parent/"vehicles.rou.xml").findall("vehicle")}
    people = {p.get("id") for p in ET.parse(source.parent/"people.rou.xml").findall("person")}
    assert len(cars) == 973 and len(people) == 217 and cars.isdisjoint(people)
    assert len(lamps) == 8 and {ob.name for ob in agents} == cars | people
    assert scene.frame_start == 1 and scene.frame_end == 86400 and scene.render.fps == 24

    mapping = json.loads((source.parents[1]/"scene/signal_map.json").read_text())
    colors = {"G":(.07,.95,.18),"r":(.95,.04,.035),"y":(1,.67,.035)}
    seconds = {0,25,39,40,45,46,48,49,51,67,68,89,90,93,94,900,1800,2700,3599}
    signal_rows = ET.parse(source/"tls.xml").findall("tlsState")
    with gzip.open(source/"trajectories.xml.gz", "rb") as f:
        seen = set()
        for _, step in ET.iterparse(f, events=["end"]):
            if step.tag != "timestep":
                continue
            t = int(float(step.get("time")))
            if t in seconds:
                scene.frame_set(1+24*t)
                active = {p.get("id") for p in step}
                visible = {ob.name for ob in agents if not ob.hide_viewport and not ob.hide_render}
                assert active == visible
                for point in step:
                    ob = agents[point.get("id")]
                    x, y = float(point.get("x"))-250, float(point.get("y"))-250
                    if point.tag == "vehicle":
                        angle = -math.radians(float(point.get("angle")))
                        x += 2.5*math.sin(angle)
                        y -= 2.5*math.cos(angle)
                        assert abs(math.remainder(ob.rotation_euler.z-angle,2*math.pi)) < .001
                    assert abs(ob.location.x-x)<.001 and abs(ob.location.y-y)<.001
                for i, ch in enumerate(signal_rows[t].get("state")):
                    link = mapping["links"][str(i)]
                    mat = bpy.data.materials[f"{i} {link['kind']} {link['arm']}"]
                    assert all(abs(a-b)<1e-5 for a,b in zip(mat.diffuse_color,colors[ch]))
                seen.add(t)
            step.clear()
    assert seen == seconds
    print(f"{source.name}: verified 1190 agents and 8 signals at {len(seen)} FCD/TLS timestamps.", flush=True)
    if preview is not None:
        scene.frame_set(1+24*48)
        scene.render.filepath = str(preview.resolve())
        scene.render.image_settings.file_format = "PNG"
        scene.render.resolution_percentage = 80
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="SUMO pilot directory for this signal strategy")
    parser.add_argument("preview", type=Path, nargs="?")
    parser.add_argument("--original-scene", action="store_true", help="Check Group B's original straight replay")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    verify(args.source.resolve(), args.preview, original_scene=args.original_scene)
