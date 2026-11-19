"""Summarise paired runs; one hour and seed carries one vote in its stratum."""
import argparse
import csv
from pathlib import Path
from statistics import mean
from collections import defaultdict
from ped_scene import base

def read(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))

def summarize(out):
    runs=read(out/"runs.csv")
    directions=read(out/"directions.csv")
    pairs=defaultdict(dict)
    for row in runs:
        key=(row["group"],row["hour_utc"],row["seed"])
        if row["mode"] in pairs[key]:raise ValueError("duplicate run")
        pairs[key][row["mode"]]=row
    if len(pairs)!=120 or len(directions)!=1440:raise ValueError("incomplete experiment")
    metrics=("car_wait_mean","ped_wait_mean")
    contrasts=[]
    for (g,h,s),paired in sorted(pairs.items()):
        if set(paired)!={"fixed","rf","xgb"} or any(len({p[k] for p in paired.values()})!=1 for k in ("vehicles_sha256","people_sha256","cars","persons")):
            raise ValueError("Unpaired demand")
        for m in ("rf","xgb"):
            contrasts.append(dict(group=g,hour_utc=h,seed=s,mode=m,
                  **{k+"_minus_fixed":float(paired[m][k])-float(paired["fixed"][k]) for k in metrics},
                  **{k+"_minus_rf":float(paired[m][k])-float(paired["rf"][k]) for k in metrics}))
    base.table(out/"paired_differences.csv",contrasts)
    def subset(rows,group):
        return [r for r in rows if group=="all" or (r["group"]!="high_ped" if group=="original_8" else r["group"]==group)]
    def means(rows,keys):
        return {key:mean(float(r[key]) for r in rows) for key in keys}
    groups=["all","original_8","peak","regular","high_ped"]
    summary=[]
    byarm=[]
    for g in groups:
        for mode in ("fixed","rf","xgb"):
            data=[r for r in subset(runs,g) if r["mode"]==mode]
            summary.append(dict(group=g,mode=mode,runs=len(data),**means(data,metrics+("ped_wait_p95","persons_waiting","persons_crossing"))))
            for arm in ("east","west","north","south"):
                data=[r for r in subset(directions,g) if r["mode"]==mode and r["arm"]==arm]
                byarm.append(dict(group=g,mode=mode,arm=arm,**means(data,("ped_wait_mean","car_queue_mean"))))
    base.table(out/"summary.csv",summary)
    base.table(out/"direction_summary.csv",byarm)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=read(out/"paired_differences.csv")
    strata=("peak","regular","high_ped")
    hours=sorted({(strata.index(r["group"]),r["hour_utc"]) for r in rows})
    fig,axes=plt.subplots(1,2,figsize=(10,6),sharey=True,layout="constrained")
    for ax,(field,title) in zip(axes,(("car_wait_mean","Vehicle wait"),("ped_wait_mean","Pedestrian curb wait"))):
        ax.axvline(0,color=".4",lw=1)
        for j,(idx,h) in enumerate(hours):
            for mode,offset,color in (("rf",-.13,"#956425"),("xgb",.13,"#246283")):
                values=[float(r[field+"_minus_fixed"]) for r in rows if r["hour_utc"]==h and r["mode"]==mode]
                y=j+offset
                ax.plot([min(values),max(values)],[y,y],color=color,alpha=.65)
                ax.scatter(mean(values),y,color=color,s=25,label=mode.upper() if j==0 else None)
        ax.set_title(title)
        ax.set_xlabel("Seconds relative to fixed timing")
        ax.grid(axis="x",alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_yticks(range(len(hours)),[h[5:16]+"   "+("peak","regular","high ped.")[idx] for idx,h in hours])
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right")
    fig.suptitle("May validation hours | Paired mean and range across 10 seeds (UTC)")
    fig.savefig(out/"wait_differences.png",dpi=170)
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--plot",action="store_true")
    args=parser.parse_args()
    summarize(args.folder)
    if args.plot:plot(args.folder)
