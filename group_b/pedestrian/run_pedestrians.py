"""Run the verified pedestrian pilot or the frozen paired May batch."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import tempfile
from ped_scene import HERE,base,build
from ped_inputs import inputs
from ped_run import demand,execute,sha
from ped_measure import measure

def dump(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)

def simulate(hour,seed,scene,net,target,modes,detail=False):
    cars,people=demand(hour,seed,scene,target)
    files=[target/"vehicles.rou.xml",target/"people.rou.xml"]
    fingerprints=[sha(x) for x in files]
    rows,dirs,plans=[],[],[]
    for mode in modes:
        folder=target/mode
        steps,states=execute(mode,hour,seed,scene,net,folder)
        row,direction=measure(folder,scene,states,cars,people,detail)
        if row["red_entry_samples"] or [sha(x) for x in files]!=fingerprints:
            raise ValueError(f"Pairing or red-entry check failed: {hour['start']} {seed} {mode}: {row}")
        meta=dict(group=hour["group"],hour_utc=hour["start"],seed=seed,mode=mode)
        rows.append(dict(**meta,vehicles_sha256=fingerprints[0],people_sha256=fingerprints[1],**row))
        dirs.extend(dict(**meta,**item) for item in direction)
        plans.extend(dict(hour_utc=hour["start"],**item) for item in steps)
    return rows,dirs,plans

def task(hour,seed,scene,net,cache,signature):
    key=hashlib.sha256(json.dumps([hour,seed,signature],sort_keys=True).encode()).hexdigest()
    path=cache/(key+".json")
    if path.exists():return json.loads(path.read_text())
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        result=simulate(hour,seed,scene,net,Path(tmp),("fixed","rf","xgb"))
    dump(path,result)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["pilot","batch"])
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--ped-data",type=Path,default=HERE.parents[1]/"data/processed/sitpet_v1_1/pedestrian_crosswalks_15min.csv.gz")
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    net=HERE/"scene/junction.net.xml"
    if not net.exists():build(net.parent)
    scene=json.loads((net.parent/"signal_map.json").read_text())
    pilot,hours=inputs(args.ped_data)
    if args.stage=="pilot":
        r,d,p=simulate(pilot,42,scene,net,out,("fixed","xgb"),True)
        dump(out/"window_inputs.json",pilot)
    else:
        if not args.cache:parser.error("--cache is required for batch")
        seeds=list(range(42,52))
        dump(out/"selection.json",dict(rule="Keep eight original hours. For each May day block 2-8, 9-15, 16-22, 23-31 select the highest observed sum of four crosswalks over four complete aligned quarters on a date not used by the original hours or pilot. Require four vehicle validation origins. Ties: earliest UTC.",seeds=seeds,hours=hours))
        cache=args.cache.resolve()
        cache.mkdir(parents=True,exist_ok=True)
        signature=[sha(path) for path in [HERE/name for name in ("run_pedestrians.py","ped_inputs.py","ped_run.py","ped_scene.py","ped_measure.py")]]+[sha(net),sha(net.parent/"signal_map.json"),sha(Path(base.__file__)),sha(Path(base.binary("sumo")))]
        ordered={}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs={pool.submit(task,h,s,scene,net,cache,signature):(h["start"],s) for h in hours for s in seeds}
            for i,job in enumerate(as_completed(jobs),1):
                ordered[jobs[job]]=job.result()
                if i%10==0:print("Verified paired sets",i,"/",len(jobs),flush=True)
        r,d,p=[],[],[]
        for key in sorted(ordered):
            rows,dirs,plans=ordered[key]
            r.extend(rows);d.extend(dirs)
            if key[1]==42:p.extend(plans)
    base.table(out/"runs.csv",r)
    base.table(out/"directions.csv",d)
    base.table(out/"plans.csv",p)

if __name__=="__main__":main()
