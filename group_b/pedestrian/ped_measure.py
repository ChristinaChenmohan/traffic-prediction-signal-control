"""Verify realised signals, trip accounting and one-second FCD events."""
import csv
import gzip
import math
import statistics
import xml.etree.ElementTree as ET
from ped_scene import ARMS,base

def percentile(values,fraction):
    return sorted(values)[math.ceil(fraction*len(values))-1]

def measure(out,scene,states,cars,people,detail=False):
    link={ (v["kind"],v["arm"]):int(i) for i,v in scene["links"].items() }
    lane_to_arm={lane:a for a,lanes in scene["vehicle_incoming_lanes"].items() for lane in lanes}
    crossing={c["edge"]:a for a,c in scene["crossings"].items()}
    curb,enter,leave={},{},{}
    seen_cars=set()
    seen_people=set()
    queue={a:[] for a in ARMS}
    entry_on_red=[]
    conflicts=[]
    nsteps=0
    with gzip.open(out/"trajectories.xml.gz","rb") as f:
        for _,frame in ET.iterparse(f,events=["end"]):
            if frame.tag!="timestep":continue
            t=int(float(frame.get("time")))
            if t!=nsteps:raise ValueError("FCD time gap")
            nsteps+=1
            light=states[t]
            q=dict.fromkeys(ARMS,0)
            for v in frame.findall("vehicle"):
                seen_cars.add(v.get("id"))
                arm=lane_to_arm.get(v.get("lane"))
                if arm and float(v.get("speed"))<=.1:q[arm]+=1
            for a in ARMS:queue[a].append(q[a])
            for p in frame.findall("person"):
                pid=p.get("id")
                seen_people.add(pid)
                _,a,_=people[pid]
                edge=p.get("edge")
                if edge.startswith(":J_w") and pid not in curb:curb[pid]=t
                if edge in crossing:
                    if crossing[edge]!=a or pid not in curb:raise ValueError(f"Incorrect route for {pid}")
                    if pid not in enter:
                        enter[pid]=t
                        if light[link["ped",a]]!="G":entry_on_red.append((pid,t))
                    if light[link["car",a]]!="r" or light[link["car",base.OPPOSITE[a]]]!="r":
                        conflicts.append((pid,t))
                elif pid in enter and pid not in leave:leave[pid]=t
            frame.clear()
    if nsteps!=3600 or conflicts:
        raise ValueError(f"Invalid time grid or occupied crossing at conflicting vehicle release: {conflicts[:5]}")
    trips=ET.parse(out/"trips.xml")
    vehicle={v.get("id"):v for v in trips.findall("tripinfo") if float(v.get("depart"))>=0}
    person={v.get("id"):v for v in trips.findall("personinfo")}
    if set(vehicle)!=seen_cars or not seen_cars<=cars.keys() or seen_people!=people.keys() or person.keys()!=people.keys():
        raise ValueError("Trajectory and demand/trip ID sets differ")
    delays=[]
    finished=0
    for vid,(depart,arm) in cars.items():
        v=vehicle.get(vid)
        insertion=(float(v.get("depart")) if v is not None else 3600)-depart
        stop=float(v.get("waitingTime")) if v is not None else 0
        if insertion<0 or stop<0:raise ValueError("Negative car wait")
        finished+=v is not None and float(v.get("arrival"))>=0
        delays.append((insertion,stop))
    events=[]
    for pid,(depart,a,side) in people.items():
        end=float(person[pid].find("walk").get("arrival"))
        if end>=0 and pid not in leave:raise ValueError(f"Trip completed without observed traversal {pid}")
        wait=(enter.get(pid,3600)-curb[pid]) if pid in curb else 0
        if wait<0 or (pid in curb and curb[pid]<depart):raise ValueError("Invalid pedestrian event ordering")
        status="cleared" if pid in leave else "crossing" if pid in enter else "waiting" if pid in curb else "approaching"
        events.append(dict(id=pid,arm=a,side=side,depart_s=depart,curb_s=curb.get(pid,""),entry_s=enter.get(pid,""),
                           cleared_s=leave.get(pid,""),walk_end_s=end,curb_wait_s=wait,at_3600=status))
    dirs=[]
    for a in ARMS:
        subset=[e for e in events if e["arm"]==a]
        waits=[e["curb_wait_s"] for e in subset]
        dirs.append(dict(arm=a,persons=len(subset),ped_wait_mean=statistics.mean(waits) if waits else None,
                         ped_wait_p95=percentile(waits,.95) if waits else None,
                         car_queue_mean=statistics.mean(queue[a]),car_queue_p95=percentile(queue[a],.95),
                         ped_uncleared=sum(e["at_3600"]!="cleared" for e in subset)))
    row=dict(cars=len(cars),cars_completed=finished,cars_in_network=len(vehicle)-finished,cars_not_inserted=len(cars)-len(vehicle),
             car_stop_s=sum(y for x,y in delays),car_insertion_s=sum(x for x,y in delays),
             car_wait_mean=sum(x+y for x,y in delays)/len(cars),persons=len(people),
             ped_wait_mean=statistics.mean(e["curb_wait_s"] for e in events),
             ped_wait_p95=percentile([e["curb_wait_s"] for e in events],.95),
             persons_approaching=len(people)-len(curb),persons_waiting=len(curb)-len(enter),
             persons_crossing=len(enter)-len(leave),persons_cleared=len(leave),verified_steps=nsteps,
             occupied_conflict_steps=len(conflicts),red_entry_samples=len(entry_on_red))
    if detail:
        base.table(out/"crossing_events.csv",events)
        base.table(out/"queues_by_second.csv",[dict(second=t,**{a:queue[a][t] for a in ARMS}) for t in range(3600)])
        if entry_on_red:print("red entries",entry_on_red[:10])
    return row,dirs
