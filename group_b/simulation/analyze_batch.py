"""Read only local SUMO results. Run with a Python environment containing pandas and matplotlib."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import argparse
parser=argparse.ArgumentParser()
parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1]/"results/sumo_batch_may")
out=parser.parse_args().results
r=pd.read_csv(out/"runs.csv");q=pd.read_csv(out/"queues.csv")
keys=["group","hour_utc","seed"]
modes=["fixed","rf","xgb"]; regions=["regular","peak"]
cn={"regular":"平峰","peak":"高峰","fixed":"固定","rf":"RF","xgb":"XGBoost"}
colors=["#808994","#2175ac","#ce5837"]
if not (len(r) == 240 and len(q) == 960 and (not r.duplicated(keys + ['mode']).any())):
    raise ValueError("Check failed: len(r) == 240 and len(q) == 960 and (not r.duplicated(keys + ['mode']).any())")
if not (r.verified_signal_steps.eq(3600).all()):
    raise ValueError('Check failed: r.verified_signal_steps.eq(3600).all()')
if not (r.groupby(keys).route_sha256.nunique().eq(1).all()):
    raise ValueError('Check failed: r.groupby(keys).route_sha256.nunique().eq(1).all()')
if not (r.groupby(['group', 'hour_utc']).route_sha256.nunique().eq(10).all()):
    raise ValueError("Check failed: r.groupby(['group', 'hour_utc']).route_sha256.nunique().eq(10).all()")
if not ((r.completed + r.active + r.not_inserted).equals(r.planned)):
    raise ValueError('Check failed: (r.completed + r.active + r.not_inserted).equals(r.planned)')
w=r.pivot(index=keys,columns="mode",values="combined_seconds_per_planned").reset_index()
w["gain"]=w.xgb-w.rf
w.to_csv(out/"paired_wait.csv",index=False)
hour=w.groupby(["group","hour_utc"]).agg(fixed=("fixed","mean"),rf=("rf","mean"),xgb=("xgb","mean"),gain=("gain","mean"),
        minimum=("gain","min"),maximum=("gain","max"),rf_wins=("gain",lambda x:int((x>1e-8).sum())),ties=("gain",lambda x:int((x.abs()<1e-8).sum()))).reset_index()
hour.to_csv(out/"hour_summary.csv",index=False)
gq=q.groupby(["group","mode","approach"])[["mean","p95","maximum","at_last_step"]].mean()
gq.to_csv(out/"queue_summary.csv")
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
def save(f,name):
    f.savefig(out/name,dpi=160,bbox_inches="tight");plt.close(f)
fig,axs=plt.subplots(1,2,figsize=(12,5),layout="constrained",width_ratios=[1,1.3])
idx=hour.sort_values(["group","hour_utc"]).reset_index(drop=True)
for i,row in idx.iterrows():
    window=w[w.hour_utc==row.hour_utc]
    for j,m in enumerate(modes):axs[0].scatter(row[m],i+(j-1)*.13,color=colors[j],s=33)
    axs[1].scatter(window.gain,i+np.linspace(-.18,.18,len(window)),color="#7fa7ae",s=20)
    axs[1].scatter(row.gain,i,color="#142f48",s=42,marker="D")
for ax in axs:
    ax.set_yticks(range(len(idx)),[cn[row.group]+" "+row.hour_utc for row in idx.itertuples()])
    ax.invert_yaxis();ax.grid(axis="x",alpha=.17)
axs[0].set_xlabel("每车平均等待（秒），10 个种子均值");axs[0].set_title("三套配时的等待时间")
axs[0].legend(handles=[Line2D([],[],marker="o",ls="",color=c,label=cn[m]) for m,c in zip(modes,colors)],loc="best",fontsize=8)
axs[1].axvline(0,color="#746a65",ls="--",lw=1);axs[1].axvline(.0925,color="#996f4b",ls=":",lw=1)
axs[1].set_xlabel("XGBoost − RF（秒 / 车），正值表示 RF 等待更短")
axs[1].set_title("每点一个配对种子，菱形为时段均值")
fig.suptitle("5 月验证回放 · 时段起点为 UTC · 点线标记原样例约 +0.09 秒")
save(fig,"waiting_and_pairs.png")
fig,axs=plt.subplots(2,2,figsize=(11,7),layout="constrained",sharex=True,sharey="row")
for j,group in enumerate(regions):
    for i,k in enumerate(["mean","p95"]):
        ax=axs[i,j]
        for z,m in enumerate(modes):
            vals=[gq.loc[(group,m,a),k] for a in ["east","west","south","north"]]
            ax.bar(np.arange(4)+.25*(z-1),vals,width=.24,label=cn[m],color=colors[z])
        ax.set_title(cn[group]+(" · 平均队列" if i==0 else " · 每次运行的 P95 队列，再取平均"))
        ax.set_xticks(np.arange(4),["东进口","西进口","南进口","北进口"])
        ax.grid(axis="y",alpha=.17)
        if j==0:ax.set_ylabel("排队车辆数")
fig.legend(handles=axs[0,0].get_legend_handles_labels()[0],labels=[cn[m] for m in modes],loc="outside lower center",ncols=3)
fig.suptitle("各方向排队 · 每类 4 个时段，每时段 10 个种子")
save(fig,"queues_by_direction.png")
print(hour.round(3).to_string(index=False)); print(w.groupby("group")[modes+["gain"]].mean().round(4))
print("wins, ties",((w.gain>1e-8).sum(),(w.gain.abs()<1e-8).sum()));print(gq["mean"].unstack().round(2))
print(gq["p95"].unstack().round(2));print("pending/max",r.not_inserted.max(),r.active.max())
