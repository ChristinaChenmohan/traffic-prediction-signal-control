"""Bake or verify one paired SUMO replay in a separate Blender background process."""

import gzip
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "blender"))
from main_junction import SCOPE, animation_fingerprints, check_scope, curves


COLOR = {
    "G": (0.10, 0.94, 0.24),
    "g": (0.14, 0.72, 0.40),
    "r": (0.95, 0.055, 0.035),
    "y": (1, 0.67, 0.035),
}
ANGLES = {"north": math.pi, "east": math.pi / 2, "south": 0, "west": -math.pi / 2}
HEAD = {
    "north": (8.5, 13),
    "east": (13, -8.5),
    "south": (-8.5, -13),
    "west": (-13, 8.5),
}
PED = {
    "north": (4.6, 6.7),
    "east": (6.7, -4.6),
    "south": (-4.6, -6.7),
    "west": (-6.7, 4.6),
}


def material(name, rgb):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1)
    return m


def polygon(collection, name, points, loc, rotation, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x, y, 0) for x, y in points], [], [tuple(range(len(points)))])
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.location = loc
    obj.rotation_euler.z = rotation
    return obj


def bulbs(mapping):
    col = bpy.data.collections["Actual signal links"]
    for obj in list(col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    signs = bpy.data.collections.new("Turn signal housings")
    bpy.context.scene.collection.children.link(signs)
    plate = material("Turn sign housing", (0.075, 0.09, 0.105))
    straight = [
        (-0.12, -0.48),
        (0.12, -0.48),
        (0.12, 0.10),
        (0.37, 0.10),
        (0, 0.55),
        (-0.37, 0.10),
        (-0.12, 0.10),
    ]
    left = [
        (0.12, -0.49),
        (0.36, -0.49),
        (0.36, 0.20),
        (-0.12, 0.20),
        (-0.12, 0.45),
        (-0.55, 0.07),
        (-0.12, -0.28),
        (-0.12, -0.03),
        (0.12, -0.03),
    ]
    square = [(-0.42, -0.42), (0.42, -0.42), (0.42, 0.42), (-0.42, 0.42)]
    for arm, (x, y) in HEAD.items():
        polygon(
            signs,
            "Turn sign " + arm,
            [(-2.2, -0.77), (2.2, -0.77), (2.2, 0.77), (-2.2, 0.77)],
            (x, y, 1.85),
            ANGLES[arm],
            plate,
        )
    for i, link in enumerate(mapping["links"]):
        a = link["arm"]
        angle = ANGLES[a]
        name = f"TLS {i:02d} {a} " + link.get("move", "walk")
        mat = material(name, COLOR["r"])
        if link["kind"] == "ped":
            x, y = PED[a]
            shape = square
        else:
            m = link["move"]
            d = {"left": -1.4, "straight": 0, "right": 1.4}[m]
            x = HEAD[a][0] + d * math.cos(angle)
            y = HEAD[a][1] + d * math.sin(angle)
            shape = (
                straight
                if m == "straight"
                else left
                if m == "left"
                else [(-u, v) for u, v in reversed(left)]
            )
        obj = polygon(col, name, shape, (x, y, 1.95), angle, mat)
        obj["link_index"] = i
        obj["movement"] = a + " " + link.get("move", "crosswalk")
    return [
        next(ob.data.materials[0] for ob in col.objects if ob["link_index"] == i)
        for i in range(16)
    ]


def view_xy(p, center):
    x, y = float(p.get("x")) - center[0], float(p.get("y")) - center[1]
    angle = -math.radians(float(p.get("angle")))
    if p.tag == "vehicle":
        x += 2.5 * math.sin(angle)
        y -= 2.5 * math.cos(angle)
    return x, y, angle


def frames(path):
    with gzip.open(path / "trajectories.xml.gz", "rb") as stream:
        for _, frame in ET.iterparse(stream, events=["end"]):
            if frame.tag == "timestep":
                yield int(float(frame.get("time"))), frame
                frame.clear()


def bake(path, mapping):
    check_scope()
    scene = bpy.context.scene
    scene.frame_set(1)
    work = bpy.context.preferences
    agents = bpy.data.collections["SUMO agents"].objects
    for obj in agents:
        obj.animation_data_clear()
        obj.hide_render = True
        obj.hide_viewport = True
    routes = {
        v.get("id"): v.get("route")
        for v in ET.parse(path.parent / "vehicles.rou.xml").findall("vehicle")
    }
    peds = {
        p.get("id") for p in ET.parse(path.parent / "people.rou.xml").findall("person")
    }
    if set(routes) | peds != {obj.name for obj in agents}:
        raise ValueError("Template cohort mismatch")
    for vid, route in routes.items():
        agents[vid]["planned_turn"] = route
    lamps = bulbs(mapping)
    work.edit.keyframe_new_interpolation_type = "CONSTANT"
    previous = ""
    for line in ET.parse(path / "tls.xml").findall("tlsState"):
        s = line.get("state")
        t = int(float(line.get("time")))
        for i, ch in enumerate(s):
            if not previous or ch != previous[i]:
                lamps[i].diffuse_color = (*COLOR[ch], 1)
                lamps[i].keyframe_insert("diffuse_color", frame=1 + 24 * t)
        previous = s
    work.edit.keyframe_new_interpolation_type = "LINEAR"
    bounds = {}
    angles = {}
    for t, frame in frames(path):
        for pt in frame:
            pid = pt.get("id")
            ob = agents[pid]
            x, y, angle = view_xy(pt, mapping["center"])
            if pid not in bounds:
                bounds[pid] = [t, t]
            bounds[pid][1] = t
            car = pt.tag == "vehicle"
            ob.location = (x, y, 0.67 if car else 0.78)
            ob.keyframe_insert("location", frame=1 + 24 * t)
            if car:
                prev = angles.get(pid, angle)
                angle = prev + math.remainder(angle - prev, 2 * math.pi)
                ob.rotation_euler.z = angle
                ob.keyframe_insert("rotation_euler", index=2, frame=1 + 24 * t)
                angles[pid] = angle
    work.edit.keyframe_new_interpolation_type = "CONSTANT"
    for pid, (first, last) in bounds.items():
        for prop in ("hide_render", "hide_viewport"):
            for f, v in [
                (0, True),
                (1 + 24 * first, False),
                (1 + 24 * (last + 1), True),
            ]:
                setattr(agents[pid], prop, v)
                agents[pid].keyframe_insert(prop, frame=f)
    for block in [*agents, *lamps]:
        for (kind, _), curve in curves(block).items():
            interp = "LINEAR" if kind in ("location", "rotation_euler") else "CONSTANT"
            for key in curve.keyframe_points:
                key.interpolation = interp
    scene["signal_legend"] = (
        "Main signalized junction only. West then east, one approach at a time. North/south left turns yield. Vehicle arrows and pedestrian squares follow SUMO."
    )
    scene["operating_policy"] = mapping["operating_policy"]
    scene["source_mode"] = path.name
    scene.frame_set(1)
    work.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(
        filepath=str(path / (path.name + "_turns.blend")), compress=True
    )


def verify(path, mapping):
    check_scope()
    if bpy.context.scene.get("operating_policy") != "west_then_east":
        raise ValueError("Expected the west-then-east signal replay")
    agents = bpy.data.collections["SUMO agents"].objects
    expected_ids = {n.get("id") for n in ET.parse(path.parent / "vehicles.rou.xml").findall("vehicle")}
    expected_ids.update(n.get("id") for n in ET.parse(path.parent / "people.rou.xml").findall("person"))
    if set(agents.keys()) != expected_ids or len(expected_ids) != 1190:
        raise ValueError("The May 1 cohort differs from the SUMO demand")
    channels = {ob.name: curves(ob) for ob in agents}
    by_index = {
        o["link_index"]: curves(o.data.materials[0])
        for o in bpy.data.collections["Actual signal links"].objects
    }
    if set(by_index) != set(range(16)):
        raise ValueError("The twelve vehicle and four pedestrian signals must all be present")
    tls = ET.parse(path / "tls.xml").findall("tlsState")
    protected_left = {
        link["arm"] + ".left": i for i, link in enumerate(mapping["links"])
        if link.get("move") == "left" and link["arm"] in {"east", "west"}
    }
    bounds = {}
    maxpos = maxangle = 0.0
    point_count = tls_count = 0
    preview_t = 0
    best = -1
    for t, frame in frames(path):
        f = 1 + 24 * t
        turns_here = 0
        state = tls[t].get("state")
        for i, ch in enumerate(state):
            for j, channel in enumerate(COLOR[ch]):
                value = by_index[i]["diffuse_color", j].evaluate(f)
                if abs(value - channel) > 1.0e-5:
                    raise ValueError(
                        f"Stored lamp disagrees: t={t}, i={i}, channel={j} value={value} target={channel}"
                    )
            tls_count += 1
        for pt in frame:
            pid = pt.get("id")
            c = channels[pid]
            if pid not in bounds:
                bounds[pid] = [t, t, 0]
            bounds[pid][1] = t
            bounds[pid][2] += 1
            x, y, angle = view_xy(pt, mapping["center"])
            maxpos = max(
                maxpos,
                abs(c["location", 0].evaluate(f) - x),
                abs(c["location", 1].evaluate(f) - y),
            )
            if pt.tag == "vehicle":
                maxangle = max(
                    maxangle,
                    abs(
                        math.remainder(
                            c["rotation_euler", 2].evaluate(f) - angle, 2 * math.pi
                        )
                    ),
                )
                route = agents[pid]["planned_turn"]
                if pt.get("lane").startswith(":J_") and route in protected_left and state[protected_left[route]] == "G":
                    turns_here += 1
            point_count += 1
        if turns_here > best:
            best = turns_here
            preview_t = t
    if maxpos > 0.001 or maxangle > 0.001 or tls_count != 3600 * 16:
        raise ValueError((maxpos, maxangle, tls_count))
    if best <= 0:
        raise ValueError("No observed east/west left turn under its protected green")
    for ob in agents:
        if ob.name not in bounds:
            if not ob.hide_render or not ob.hide_viewport:
                raise ValueError("Uninserted agent visible")
            continue
        first, last, n = bounds[ob.name]
        if n != last - first + 1:
            raise ValueError("Position gap")
        for prop in ["hide_render", "hide_viewport"]:
            c = channels[ob.name][prop, 0]
            if len(c.keyframe_points) != 3 or any(
                k.interpolation != "CONSTANT" for k in c.keyframe_points
            ):
                raise ValueError("Visibility keys")
            for f, value in [
                (24 * first, 1),
                (1 + 24 * first, 0),
                (1 + 24 * last, 0),
                (1 + 24 * (last + 1), 1),
            ]:
                if c.evaluate(f) != value:
                    raise ValueError("Visibility mismatch")
    stats = dict(
        mode=path.name,
        operating_policy=mapping["operating_policy"],
        simulation_scope=SCOPE,
        animation_sha256=animation_fingerprints(),
        planned_objects=len(agents),
        observed_objects=len(bounds),
        agent_samples=point_count,
        light_samples=tls_count,
        max_position_error_m=maxpos,
        max_heading_error_rad=maxangle,
        preview_second=preview_t,
    )
    (path / "blender_check.json").write_text(json.dumps(stats, indent=2))
    if path.name == "xgb":
        scene = bpy.context.scene
        scene.frame_set(1 + 24 * preview_t)
        scene.render.filepath = str(path / "preview.png")
        scene.render.image_settings.file_format = "PNG"
        scene.render.resolution_percentage = 80
        bpy.ops.render.render(write_still=True)
    print("Verified", stats, flush=True)


if __name__ == "__main__":
    mode, folder = sys.argv[sys.argv.index("--") + 1 :]
    folder = Path(folder).resolve()
    if not bpy.app.background or folder.name not in ("fixed", "rf", "xgb"):
        raise RuntimeError("Supply a pilot mode directory")
    mapping = json.loads((folder.parents[1] / "scene/signal_map.json").read_text())
    {"bake": bake, "verify": verify}[mode](folder, mapping)
