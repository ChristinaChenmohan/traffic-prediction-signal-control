"""Run the 8-hour, 10-seed May experiment using a shared scene."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
import hashlib, json, statistics, tempfile
import sumo_core as base

def select():
    data = {datetime.fromisoformat(t):v for t,v in base.load_windows().items()}
    hrs=[]
    for t in sorted(data):
        if t.day==1 or t.minute or (t+timedelta(hours=2)).month!=5:continue  # Frozen local-May selection (UTC+2).
        times=[t+timedelta(minutes=15*i) for i in range(4)]
        if not all(s in data for s in times):continue
        counts=[sum(data[s][a]["actual"] for a in base.ARMS) for s in times]
        hrs.append((t,min(counts),max(counts),statistics.mean(counts)))
    q=statistics.quantiles([h[3] for h in hrs],n=4,method="inclusive")
    chosen=[]
    for lo,hi in [(2,8),(9,15),(16,22),(23,31)]:
        used=set()
        for cls in ["peak","regular"]:
            group=[h for h in hrs if lo<=h[0].day<=hi and h[0].day not in used and
                   (h[1]>=420 if cls=="peak" else h[2]<420 and q[0]<=h[3]<=q[1])]
            median=statistics.median(h[3] for h in group)
            t,low,high,mean=min(group,key=lambda h:(abs(h[3]-median),h[0]))
            used.add(t.day)
            times=[t+timedelta(minutes=15*i) for i in range(4)]
            chosen.append(dict(group=cls,hour=t.strftime("%m-%d %H:%M"),origins=[str(s) for s in times],
                               values=[data[s] for s in times],minimum=low,maximum=high,mean=mean))
    return chosen,q,len(hrs)

def simulate(task):
    hour,seed=task
    with tempfile.TemporaryDirectory(dir=base.ROOT) as tmp:
        rows,queues,plans,digest = base.replay_hour(hour["origins"],hour["values"],seed,
            base.SCENE/"junction.net.xml",Path(tmp))
    meta = dict(group=hour["group"],hour_utc=hour["hour"],seed=seed)
    return ([dict(**meta,route_sha256=digest,**r) for r in rows],
            [dict(**meta,**q) for q in queues],
            [dict(**meta,**p) for p in plans] if seed==42 else [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Optional persistent per-triplet restart cache")
    args = parser.parse_args()
    OUT = args.output.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    hours,q,n=select()
    seeds=list(range(42,52))
    (OUT/"selection.json").write_text(json.dumps(dict(eligible_hours=n,regular_mean_range=q[:2],selected=hours,seeds=seeds),indent=2))
    tasks=[(h,s) for h in hours for s in seeds]
    checkpoint = args.cache or (OUT/"paired_runs")
    checkpoint.mkdir(parents=True,exist_ok=True)
    # Each finished triplet is atomic and reusable for this exact protocol.
    def key(t):
        h,s=t
        signature=hashlib.sha256(json.dumps([h,s,Path(__file__).read_text(encoding="utf8"),Path(base.__file__).read_text(encoding="utf8"),hashlib.sha256((base.SCENE/"junction.net.xml").read_bytes()).hexdigest()]).encode()).hexdigest()[:20]
        return checkpoint/(signature+".json")
    missing=[t for t in tasks if not key(t).exists()]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,(task,res) in enumerate(zip(missing,pool.map(simulate,missing)),1):
            dest=key(task); temp=dest.with_suffix(".tmp");temp.write_text(json.dumps(res));temp.replace(dest)
            if i%10==0: print("completed new triplets",i,"/",len(missing),flush=True)
    rows=[];queues=[];plans=[]
    for task in tasks:
        a,b,c=json.loads(key(task).read_text(encoding="utf8"))
        if not (len(a) == 3 and len(b) == 12 and (len({r['route_sha256'] for r in a}) == 1)):
            raise ValueError("Check failed: len(a) == 3 and len(b) == 12 and (len({r['route_sha256'] for r in a}) == 1)")
        rows.extend(a);queues.extend(b);plans.extend(c)
    base.table(OUT/"runs.csv",rows);base.table(OUT/"queues.csv",queues);base.table(OUT/"plans.csv",plans)

if __name__=="__main__":main()
