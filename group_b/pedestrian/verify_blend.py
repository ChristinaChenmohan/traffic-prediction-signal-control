from pathlib import Path
import bpy,gzip,xml.etree.ElementTree as E,json,math
d=Path(bpy.data.filepath).parent
a=bpy.data.collections["SUMO agents"].objects
s=bpy.context.scene
assert len(a)==1190 and s.frame_end==86400
m=json.loads((d.parents[1]/"scene/signal_map.json").read_text())
states=E.parse(d/"tls.xml").findall("tlsState")
sec={0,25,39,40,45,46,48,49,51,67,68,89,90,93,94,900,1800,2700,3599}
palette={"G":(.07,.95,.18),"r":(.95,.04,.035),"y":(1,.67,.035)}
counts=0
with gzip.open(d/"trajectories.xml.gz","rb") as f:
    for _,e in E.iterparse(f,events=["end"]):
        if e.tag!="timestep":continue
        t=int(float(e.get("time")))
        if t in sec:
            s.frame_set(1+24*t)
            active={p.get("id") for p in e}
            assert active=={ob.name for ob in a if not ob.hide_viewport and not ob.hide_render},(t,"visibility")
            for p in e:
                obj=a[p.get("id")]
                x,y=float(p.get("x"))-250,float(p.get("y"))-250
                if p.tag=="vehicle":
                    theta=-math.radians(float(p.get("angle")))
                    x+=2.5*math.sin(theta)
                    y-=2.5*math.cos(theta)
                assert abs(obj.location.x-x)<0.001 and abs(obj.location.y-y)<0.001,(t,p.attrib)
            for idx,ch in enumerate(states[t].get("state")):
                link=m["links"][str(idx)]
                mat=bpy.data.materials[f"{idx} {link['kind']} {link['arm']}"]
                assert all(abs(v-w)<1e-5 for v,w in zip(mat.diffuse_color,palette[ch])),(t,idx,ch,mat.diffuse_color[:])
            counts+=1
        e.clear()
assert counts==len(sec)
print("REOPEN PASS",d.name,counts,"timestamps, all active objects/positions and all eight signal colours")
