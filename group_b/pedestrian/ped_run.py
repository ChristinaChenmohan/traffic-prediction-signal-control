"""Generate paired demand, signals and SUMO replay files for an hour."""
import hashlib
import math
import random
import xml.etree.ElementTree as ET

from ped_scene import ARMS, EW, NS, WALK_SPEED, MIN_WALK, base

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def demand(hour, seed, scene, out):
    counts = {(i,a):w[a]["actual"] for i,w in enumerate(hour["vehicles"]) for a in ARMS}
    cars = base.routes(counts, seed, out/"vehicles.rou.xml")
    people = {}
    rng = random.Random(f"pedestrian-v1/{seed}")
    for i,window in enumerate(hour["pedestrians"]):
        for arm in ARMS:
            for k in range(window[arm]):
                pid=f"p.{arm}.{i}.{k}"
                people[pid]=(900*i+rng.randrange(900),arm,rng.choice(("in","out")))
    root = ET.Element("routes")
    ET.SubElement(root,"vType",id="walker",vClass="pedestrian",maxSpeed=str(WALK_SPEED),speedFactor="1",speedDev="0")
    for pid,(sec,arm,side) in sorted(people.items(),key=lambda p:(p[1][0],p[0])):
        other="out" if side=="in" else "in"
        start=f"{arm}_{side}"
        end=f"{arm}_{other}"
        def position(edge):
            return scene["sidewalk_lengths"][edge]-0.5 if edge.endswith("_in") else 0.5
        person=ET.SubElement(root,"person",id=pid,type="walker",depart=str(sec),departPos=str(position(start)))
        ET.SubElement(person,"walk",attrib={"from":start,"to":end,"arrivalPos":str(position(end)),"speed":str(WALK_SPEED)})
    base.xml(out/"people.rou.xml",root)
    return cars,people

def signals(mode, hour, scene, out):
    root=ET.Element("additional")
    logic=ET.SubElement(root,"tlLogic",id="J",programID=mode,type="static",offset="0")
    links=[scene["links"][str(i)] for i in range(len(scene["links"]))]
    clearance=scene["clearance_s"]
    lower=max(20, MIN_WALK+clearance)
    if lower>40:
        raise ValueError("Infeasible green budget")
    states=[]
    plans=[]
    for stamp,flow in zip(hour["origins"],hour["vehicles"]):
        split=40
        if mode!="fixed":
            ew=max(flow[a][mode] for a in EW)
            ns=max(flow[a][mode] for a in NS)
            if ew+ns:
                split=max(lower,min(80-lower,math.floor(80*ew/(ew+ns)+.5)))
        plans.append(dict(origin=stamp,mode=mode,ew_s=split,ns_s=80-split,clearance_s=clearance))
        for _ in range(10):
            for driving,walking,budget in ((EW,NS,split),(NS,EW,80-split)):
                for seconds,car,ped in ((budget-clearance,"G","G"),(clearance,"G","r"),(3,"y","r"),(2,"r","r")):
                    colors="".join(car if l["kind"]=="car" and l["arm"] in driving else
                                   ped if l["kind"]=="ped" and l["arm"] in walking else "r" for l in links)
                    index=len(logic)
                    ET.SubElement(logic,"phase",duration=str(seconds),state=colors)
                    states.extend([(index,colors)]*seconds)
    ET.SubElement(root,"timedEvent",type="SaveTLSStates",source="J",dest="tls.xml")
    base.xml(out/"control.add.xml",root)
    return states,plans

def execute(mode,hour,seed,scene,net,out):
    out.mkdir(parents=True,exist_ok=True)
    states,plans=signals(mode,hour,scene,out)
    root=ET.Element("configuration")
    for group,items in {
        "input":{"net-file":base.relative_path(net,out),"route-files":"../vehicles.rou.xml,../people.rou.xml","additional-files":"control.add.xml"},
        "time":{"begin":0,"end":3600,"step-length":1},
        "processing":{"time-to-teleport":-1,"pedestrian.striping.jamtime":10000,"pedestrian.striping.dawdling":0},
        "random_number":{"seed":seed},
        "output":{"tripinfo-output":"trips.xml","tripinfo-output.write-unfinished":"true","fcd-output":"trajectories.xml.gz","precision":4}
    }.items():
        node=ET.SubElement(root,group)
        for k,v in items.items():ET.SubElement(node,k,value=str(v))
    base.xml(out/"run.sumocfg",root)
    base.run_tool("sumo",["-c","run.sumocfg","--no-step-log","true","--duration-log.disable","true"],out)
    log=(out/"sumo.log").read_text(errors="replace")
    if log.strip():
        # Keep the diagnostics; active safety faults must not be accepted.
        if any(s in log.lower() for s in ("collision","teleporting","no connection","emergency braking","jammed")):
            raise ValueError(log[:2000])
    actual=ET.parse(out/"tls.xml").findall("tlsState")
    if len(states)!=3600 or len(actual)!=3600:
        raise ValueError("Missing signal samples")
    for t,(node,(index,color)) in enumerate(zip(actual,states)):
        if (float(node.get("time")),node.get("id"),node.get("programID"),int(node.get("phase")),node.get("state"))!=(t,"J",mode,index,color):
            raise ValueError(f"Actual signals differ at {t}")
    return plans,[n.get("state") for n in actual]
