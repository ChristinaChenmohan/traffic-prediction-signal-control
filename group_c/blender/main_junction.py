"""Prepare a C replay template from a Group B May 1 pilot in Blender background mode."""
from array import array
import hashlib
from pathlib import Path
import struct
import sys

import bpy


SCOPE = "main_signalized_junction"
CAPTION = "Main junction only"
CAPTION_OBJECT = "Simulation scope"
SCOPE_NOTE = "仅模拟主信号路口的车辆转向和四条人行横道。"


def check_road_geometry():
    forbidden = ("NW slip lane - static", "NW | ", "NW island | ")
    for blocks in (bpy.data.collections, bpy.data.objects, bpy.data.meshes, bpy.data.materials):
        found = [b.name for b in blocks if b.name.startswith(forbidden)]
        if found:
            raise ValueError(f"Outer slip-road geometry remains in the Blender file: {found}")
    junction = bpy.context.scene.collection.children["Junction"].objects
    expected = {"EW road", "NS road", "EW sidewalks", "NS sidewalks"}
    expected.update(f"Zebra {arm} {i}" for arm in ("north", "east", "south", "west") for i in range(8))
    actual = {ob.name for ob in junction if ob.type == "MESH"}
    if actual != expected:
        raise ValueError(f"Main road or crosswalk geometry differs: {actual ^ expected}")


def check_scope():
    check_road_geometry()
    scene = bpy.context.scene
    caption = scene.objects.get(CAPTION_OBJECT)
    if (scene.get("simulation_scope") != SCOPE or scene.get("scope_note") != SCOPE_NOTE
            or caption is None or caption.type != "FONT" or caption.data.body != CAPTION
            or caption.hide_render or caption.hide_viewport or caption.animation_data):
        raise ValueError("The main-junction caption or scene scope is missing")


def prepare_template(output):
    scene = bpy.context.scene
    check_road_geometry()
    if scene.objects.get(CAPTION_OBJECT) is None:
        letters = bpy.data.curves.new(CAPTION_OBJECT, type="FONT")
        letters.body = CAPTION
        letters.size = 0.78
        caption = bpy.data.objects.new(CAPTION_OBJECT, letters)
        scene.collection.children["Junction"].objects.link(caption)
        caption.location = (-18.65, 17.45, 0.15)
        ink = bpy.data.materials.new("Scope lettering")
        ink.diffuse_color = (0.82, 0.86, 0.89, 1)
        letters.materials.append(ink)
    scene["simulation_scope"] = SCOPE
    scene["scope_note"] = SCOPE_NOTE
    check_scope()
    if output.suffix.lower() != ".blend" or output == Path(bpy.data.filepath).resolve():
        raise ValueError("Choose a .blend output separate from the Group B source")
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True)


def curves(block):
    animation = block.animation_data
    if not animation or not animation.action:
        return {}
    return {
        (curve.data_path, curve.array_index): curve
        for layer in animation.action.layers
        for strip in layer.strips
        for bag in strip.channelbags if bag.slot == animation.action_slot
        for curve in bag.fcurves
    }


def animation_fingerprints():
    """Hash replay IDs, frame-one values, visibility and the exact constant/linear keyframes."""
    scene = bpy.context.scene
    scene.frame_set(1)
    groups = {name: [] for name in ("vehicles", "pedestrians", "signals")}
    for ob in bpy.data.collections["SUMO agents"].objects:
        group = "pedestrians" if ob.name.startswith("p.") else "vehicles"
        start = (*ob.location, *ob.rotation_euler, *ob.scale, ob.hide_render, ob.hide_viewport)
        groups[group].append((ob.name, ob, start))
    for ob in bpy.data.collections["Actual signal links"].objects:
        material = ob.data.materials[0]
        groups["signals"].append((ob.name, material, tuple(material.diffuse_color)))
    result = {}
    for name, blocks in groups.items():
        h = hashlib.sha256()
        h.update(struct.pack("<iiif", scene.frame_start, scene.frame_end, scene.render.fps, scene.render.fps_base))
        for identifier, block, start in sorted(blocks, key=lambda item: item[0]):
            h.update(identifier.encode("utf-8") + b"\0")
            h.update(struct.pack(f"<{len(start)}f", *start))
            for (channel, axis), curve in sorted(curves(block).items()):
                if curve.mute or curve.modifiers:
                    raise ValueError(f"Unexpected modified curve on {identifier}")
                points = curve.keyframe_points
                coords = array("f", [0]) * (2 * len(points))
                points.foreach_get("co", coords)
                if sys.byteorder != "little":
                    coords.byteswap()
                h.update((channel + "/" + curve.extrapolation).encode("utf-8") + b"\0")
                h.update(struct.pack("<ii", axis, len(points)))
                h.update(coords.tobytes())
                # All movement is linear and all visibility and light changes are constant.
                h.update(bytes({"CONSTANT": 0, "LINEAR": 1}[p.interpolation] for p in points))
        result[name] = h.hexdigest()
    return result


if __name__ == "__main__":
    if not bpy.app.background or not bpy.data.filepath:
        raise RuntimeError("Open the Group B May 1 replay in Blender background mode")
    prepare_template(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
