import csv
from datetime import datetime,timedelta
import gzip
import json

from ped_scene import ARMS,base

def inputs(path):
    data=base.load_windows()
    ped={}
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as src:
        for r in csv.DictReader(src):
            t=r["interval_start_utc"]
            if t.startswith("2025-05-") and r["pedestrian_coverage_complete"]=="True":
                ped[t]={a:int(r[f"{a}_pedestrian_crosswalk_entries"]) for a in ARMS}
            if t=="2025-05-31 23:45:00+00:00":break
    def hour(stamp,group):
        t=datetime.fromisoformat(stamp)
        origins=[str(t+timedelta(minutes=i*15)) for i in range(4)]
        if any(s not in ped or s not in data for s in origins):
            return None
        people=[ped[s] for s in origins]
        return dict(start=stamp,group=group,origins=origins,vehicles=[data[s] for s in origins],
                    pedestrians=people,entries=sum(sum(q.values()) for q in people))
    pilot=hour("2025-05-01 07:45:00+00:00","pilot")
    old=json.loads((base.ROOT/"results/sumo_batch_may/selection.json").read_text())["selected"]
    hours=[hour(h["origins"][0],h["group"]) for h in old]
    if not pilot or not all(hours):raise ValueError("Missing paired input")
    # Four calendar blocks. Select the busiest complete clock hour on a fresh date per block.
    used={h["start"][:10] for h in hours+[pilot]}
    candidates=[hour(t,"high_ped") for t in sorted(data) if t[14:16]=="00" and t[:10] not in used]
    candidates=[h for h in candidates if h and h["origins"][-1].startswith("2025-05-")]
    for first,last in ((2,8),(9,15),(16,22),(23,31)):
        options=[h for h in candidates if first<=int(h["start"][8:10])<=last]
        hours.append(min(options,key=lambda h:(-h["entries"],h["start"])))
    return pilot,hours
