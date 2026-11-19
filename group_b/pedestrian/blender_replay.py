"""Bake a self-contained pilot .blend. Invoke in Blender background mode with -- pilot/<mode>."""
import gzip
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import bpy
from mathutils import Quaternion

if not bpy.app.background:
    raise RuntimeError("Run this builder in a separate Blender background process.")
folder=Path(sys.argv[sys.argv.index("--")+1]).resolve()
if folder.name not in {"xgb","fixed"}:
    raise ValueError("Choose pilot/xgb or pilot/fixed")
root=folder.parents[1]
mapping=json.loads((root/"scene/signal_map.json").read_text())
net=ET.parse(root/"scene/junction.net.xml")
junction=net.find(".//junction[@id='J']")
cx,cy=(float(junction.get(k)) for k in ("x","y"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.fps=24
scene.frame_start=1
scene.frame_end=86400
scene.render.engine="BLENDER_WORKBENCH"
scene.display.shading.color_type="MATERIAL"
scene.display.shading.light="STUDIO"
scene.render.resolution_x=1000
scene.render.resolution_y=1000
scene.render.resolution_percentage=100
bpy.context.preferences.filepaths.save_version=0
geom=bpy.data.collections.new("Junction"); scene.collection.children.link(geom)
agents=bpy.data.collections.new("SUMO agents"); scene.collection.children.link(agents)
lights=bpy.data.collections.new("Actual signal links"); scene.collection.children.link(lights)

def material(name,rgb):
    m=bpy.data.materials.new(name)
    m.diffuse_color=(*rgb,1)
    return m

def mesh(name,dims,mat,round_body=False):
    if round_body:bpy.ops.mesh.primitive_uv_sphere_add(segments=10,ring_count=6)
    else:bpy.ops.mesh.primitive_cube_add(size=2)
    ob=bpy.context.object
    data=ob.data
    for v in data.vertices:
        for i in range(3):v.co[i]*=dims[i]/2
    data.name=name
    data.materials.append(mat)
    bpy.data.objects.remove(ob,do_unlink=True)
    return data

def obj(name,data,loc,collection):
    ob=bpy.data.objects.new(name,data)
    collection.objects.link(ob)
    ob.location=loc
    return ob

def flat(name,dims,center,color):
    return obj(name,mesh(name,dims,color),center,geom)

road=material("Asphalt",(.095,.11,.14))
curb=material("Pavement",(.38,.40,.42))
stripe=material("Crosswalk marking",(.82,.85,.84))
flat("EW sidewalks",(500,11.4,.08),(0,0,-.09),curb)
flat("NS sidewalks",(11.4,500,.08),(0,0,-.10),curb)
flat("EW road",(500,6.4,.08),(0,0,0),road)
flat("NS road",(6.4,500,.08),(0,0,.01),road)
for a,c in mapping["crossings"].items():
    ends=c["endpoints"]
    x=sum(p[0] for p in ends)/2-cx
    y=sum(p[1] for p in ends)/2-cy
    horizontal=a in ("north","south")
    for i in range(8):
        delta=(i-3.5)*.8
        flat(f"Zebra {a} {i}",(.38,3.4,.025) if horizontal else (3.4,.38,.025),
             (x+(delta if horizontal else 0),y+(0 if horizontal else delta),.066),stripe)
car_mesh=mesh("Passenger car proxy",(1.8,5.0,1.1),material("Vehicles",(.10,.47,.82)))
ped_mesh=mesh("Walking person proxy",(.50,.50,1.35),material("Walkers",(.99,.60,.12)),True)
signal_at={"north":(-2,9),"east":(9,2),"south":(2,-9),"west":(-9,-2)}
ped_at={"north":(4.6,6.7),"east":(6.7,-4.6),"south":(-4.6,-6.7),"west":(-6.7,4.6)}
palette={"G":(.07,.95,.18),"g":(.07,.95,.18),"r":(.95,.04,.035),"y":(1,.67,.035)}
bulbs=[]
for i in range(8):
    l=mapping["links"][str(i)]
    name=f'{i} {l["kind"]} {l["arm"]}'
    m=material(name,(.1,.1,.1))
    is_ped=l["kind"]=="ped"
    at=(ped_at if is_ped else signal_at)[l["arm"]]
    obj(name,mesh(name,(.90,.90,.5) if is_ped else (1.05,1.05,.65),m,not is_ped),(*at,1.9),lights)
    bulbs.append(m)
bpy.context.preferences.edit.keyframe_new_interpolation_type="CONSTANT"
previous=""
for node in ET.parse(folder/"tls.xml").findall("tlsState"):
    s=node.get("state")
    t=int(float(node.get("time")))
    for i,ch in enumerate(s):
        if not previous or previous[i]!=ch:
            bulbs[i].diffuse_color=(*palette[ch],1)
            bulbs[i].keyframe_insert("diffuse_color",frame=1+24*t)
    previous=s
objects={}
bounds={}
angles={}
bpy.context.preferences.edit.keyframe_new_interpolation_type="LINEAR"
with gzip.open(folder/"trajectories.xml.gz","rb") as f:
    for _,step in ET.iterparse(f,events=["end"]):
        if step.tag!="timestep":continue
        t=int(float(step.get("time")))
        for point in step:
            pid=point.get("id")
            car=point.tag=="vehicle"
            if pid not in objects:
                objects[pid]=obj(pid,car_mesh if car else ped_mesh,(0,0,0),agents)
                bounds[pid]=[t,t]
            bounds[pid][1]=t
            ob=objects[pid]
            x,y=float(point.get("x"))-cx,float(point.get("y"))-cy
            theta=-math.radians(float(point.get("angle")))
            if car: # SUMO vehicle coordinates refer to centre of front bumper.
                x+=2.5*math.sin(theta)
                y-=2.5*math.cos(theta)
            ob.location=(x,y,.67 if car else .78)
            ob.keyframe_insert("location",frame=1+24*t)
            if car:
                theta=angles.get(pid,theta)+math.remainder(theta-angles.get(pid,theta),2*math.pi)
                if angles.get(pid)!=theta:
                    ob.rotation_euler.z=theta
                    ob.keyframe_insert("rotation_euler",index=2,frame=1+24*t)
                angles[pid]=theta
        step.clear()
bpy.context.preferences.edit.keyframe_new_interpolation_type="CONSTANT"
for pid,ob in objects.items():
    first,last=bounds[pid]
    for prop in ("hide_viewport","hide_render"):
        for frame,hidden in ((0,True),(1+24*first,False),(1+24*(last+1),True)):
            setattr(ob,prop,hidden)
            ob.keyframe_insert(prop,frame=frame)
# Set stored F-curves explicitly; keyframe preferences alone vary by Blender version.
for action in bpy.data.actions:
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    interpolation = "LINEAR" if curve.data_path in ("location","rotation_euler") else "CONSTANT"
                    for key in curve.keyframe_points:
                        key.interpolation = interpolation
camera=bpy.data.cameras.new("Top view")
cam=obj("Top view",camera,(0,0,60),geom)
camera.type="ORTHO"; camera.ortho_scale=40; scene.camera=cam
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=="VIEW_3D":
            area.spaces.active.region_3d.view_perspective="CAMERA"
            area.spaces.active.shading.color_type="MATERIAL"
            area.spaces.active.overlay.show_overlays=False
scene["signal_legend"]="Round: vehicle. Square: pedestrian. North is up. Blue: cars. Amber: pedestrians."
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(folder/(folder.name+"_replay.blend")),compress=True)
print(f"Baked {len(objects)} agents, 8 signals, {scene.frame_end} frames.")
