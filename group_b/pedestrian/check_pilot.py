"""Cross-check May 1 FCD, route files, waits and published summaries at one-second resolution."""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET
from math import isclose
import argparse

def verify(folder):
    r=folder.parent
    scene=json.loads((r.parent/"scene/signal_map.json").read_text())
    mode=folder.name
    tls=[e.get("state") for e in ET.parse(folder/"tls.xml").findall("tlsState")]
    def rows(name):
        with name.open() as f:return list(csv.DictReader(f))
    result=next(row for row in rows(r/"runs.csv") if row["mode"]==mode)
    targets={v.get("id"):float(v.get("depart")) for v in ET.parse(r/"vehicles.rou.xml").findall("vehicle")}
    events={row["id"]:row for row in rows(folder/"crossing_events.csv")}
    plans=ET.parse(r/"people.rou.xml").findall("person")
    if set(events)!={p.get("id") for p in plans}:raise ValueError("Missing persons")
    carindex={v["arm"]:int(i) for i,v in scene["links"].items() if v["kind"]=="car"}
    carlinks={e.get("via"):int(e.get("linkIndex")) for e in ET.parse(r.parent/"scene/junction.net.xml").findall(".//connection[@tl='J']") if e.get("from").endswith("_in")}
    crossing={v["edge"]:k for k,v in scene["crossings"].items()}
    entered=set()
    stopped=Counter()
    present={}
    observed={}
    with gzip.open(folder/"trajectories.xml.gz","rb") as f:
        for _,step in ET.iterparse(f,events=["end"]):
            if step.tag!="timestep":continue
            t=int(float(step.get("time")))
            for v in step.findall("vehicle"):
                vid=v.get("id")
                present.setdefault(vid,t)
                if float(v.get("speed"))<.1:stopped[vid]+=1
                lane=v.get("lane")
                if lane in carlinks and vid not in entered:
                    entered.add(vid)
                    if tls[t][carlinks[lane]]=="r":
                        raise ValueError(f"First internal lane sample on red: {vid} {t}")
            for p in step.findall("person"):
                pid=p.get("id")
                obs=observed.setdefault(pid,{})
                edge=p.get("edge")
                if edge.startswith(":J_w"):obs.setdefault("curb_s",t)
                if edge in crossing:
                    if events[pid]["arm"]!=crossing[edge]:raise ValueError("Crosswalk mismatch")
                    obs.setdefault("entry_s",t)
                elif "entry_s" in obs:obs.setdefault("cleared_s",t)
            step.clear()
    for p,ev in events.items():
        for k in ("curb_s","entry_s","cleared_s"):
            if str(observed[p].get(k,""))!=ev[k]:raise ValueError("Pedestrian event mismatch")
        curb=observed[p].get("curb_s",3600)
        if int(ev["curb_wait_s"])!=observed[p].get("entry_s",3600)-curb:raise ValueError("Pedestrian wait mismatch")
    wait=sum(int(v["curb_wait_s"]) for v in events.values())/len(events)
    if not isclose(wait,float(result["ped_wait_mean"])):raise ValueError("Average pedestrian wait mismatch")
    trips={e.get("id"):e for e in ET.parse(folder/"trips.xml").findall("tripinfo") if float(e.get("depart"))>=0}
    if present!={p:int(float(e.get("depart"))) for p,e in trips.items()}:raise ValueError("Car departure mismatch")
    total=sum(stopped.values())+sum(present.get(p,3600)-t for p,t in targets.items())
    if not isclose(total/len(targets),float(result["car_wait_mean"]),abs_tol=.01):
        raise ValueError("Independent FCD stop and insertion wait disagree")
    return dict(mode=mode,car_entered_internal_lane=len(entered),car_first_internal_red=0,
                fcd_car_wait_mean=total/len(targets),tripinfo_car_wait_mean=float(result["car_wait_mean"]),
                fcd_ped_wait_mean=wait,matched_ped_events=len(observed))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("pilot",type=Path)
    root=parser.parse_args().pilot.resolve()
    checks=[verify(root/m) for m in ("fixed","xgb")]
    (root/"independent_check.json").write_text(json.dumps(checks,indent=2))
    print(checks)
