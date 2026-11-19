from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.dates import HourLocator, DateFormatter
from zoneinfo import ZoneInfo

import argparse
from matplotlib.font_manager import fontManager

def comparison_figures(d, out):
    t = "origin_timestamp_utc"
    order = ["persistence","linear","knn","tree","rf","xgb"]
    label = dict(zip(order, ["上一时段基线","线性回归","KNN","单棵回归树","RF","XGBoost"]))
    color = dict(zip(order, ["#56606c","#89799e","#658c9a","#a08f6c","#12649b","#c14a23"]))
    style = dict(zip(order, [":","--","-.",(0,(4,2,1,2,1,2)),"--","-"]))
    mae=d.groupby("model").ae.mean().sort_values()
    plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.unicode_minus":False,"figure.facecolor":"white"})
    def save(fig,name):
        fig.savefig(out/name,dpi=175,bbox_inches="tight",pad_inches=.18)
        plt.close(fig)
    def emphasis(m):
        return m in ["rf","xgb"]
    def key(m):
        return Line2D([],[],lw=2.7 if emphasis(m) else 1.5,ls=style[m],color=color[m],label=label[m])

    fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
    for i,(m,v) in enumerate(mae.items()):
        ax.scatter(v,i,color=color[m],s=105 if emphasis(m) else 55,zorder=3)
        ax.text(v+.06,i,f"{v:.2f}",va="center",color=color[m],weight="bold" if emphasis(m) else "normal")
    ax.axvline(mae.persistence,ls=":",color=color["persistence"],lw=1)
    ax.set(yticks=range(6),yticklabels=[label[m] for m in mae.index],xlim=(7.85,11.35),ylim=(5.6,-.6),
           xlabel="MAE（辆 / 进口 / 15 分钟） · 越靠左越准",title="5 月整体预测误差   |   1,851 个预测时刻")
    ax.grid(axis="x",alpha=.17)
    save(fig,"01_ranking.png")

    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharex=True,sharey=True,layout="constrained")
    for ax,sub,title in zip(axes,["high_volume","peak_clock"],["实际高流量","固定繁忙时段"]):
        high=d[d[sub]]
        scores=high.groupby("model").ae.mean()
        for i,(m,v) in enumerate(mae.items()):
            h=scores[m]
            ax.plot([v,h],[i,i],color=color[m],lw=2.7 if emphasis(m) else 1.4)
            ax.scatter(v,i,facecolor="white",edgecolor=color[m],s=45,zorder=3)
            ax.scatter(h,i,color=color[m],s=55,zorder=3)
            ax.text(h+.08,i,f"{h:.2f}",va="center",color=color[m])
        ax.set(title=f"{title}  ·  {high[t].nunique()} 个时刻",xlim=(7.7,12.6),ylim=(5.6,-.6),
               yticks=range(6),yticklabels=[label[m] for m in mae.index],xlabel="MAE（辆 / 进口 / 15 分钟）")
        ax.grid(axis="x",alpha=.17)
    fig.suptitle("高峰时误差增加多少？   空心为全月，实心为高峰",fontsize=16)
    save(fig,"02_peaks.png")

    fig,(ax,tab)=plt.subplots(1,2,figsize=(11,4.7),width_ratios=[1.65,1],layout="constrained")
    rates={}
    for m in order:
        err=np.sort(d.loc[d.model==m,"ae"])
        rate=np.arange(1,len(err)+1)*100/len(err)
        ax.step(np.r_[0,err],np.r_[0,rate],where="post",label=label[m],color=color[m],ls=style[m],
                lw=2.3 if emphasis(m) else 1.2)
        rates[m]=[100*np.mean(err<=k) for k in (5,10,15)]
    for k in (5,10,15): ax.axvline(k,lw=.7,color="#777777",alpha=.4)
    ax.set(xlim=(0,40),ylim=(0,101),xlabel="允许的绝对误差（辆）",ylabel="误差未超过该值的预测占比（%）")
    ax.grid(axis="y",alpha=.17)
    tab.axis("off")
    table=tab.table(cellText=[[label[m]]+[f"{n:.1f}%" for n in rates[m]] for m in order],
                    colLabels=["方法","≤5 辆","≤10 辆","≤15 辆"],cellLoc="center",bbox=[0,.14,1,.72],colWidths=[.34,.22,.22,.22])
    table.auto_set_font_size(False);table.set_fontsize(10)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e9eef0" if r==0 else ("#f2f6f7" if r%2 else "white"))
        if r: cell.get_text().set_color(color[order[r-1]])
    fig.suptitle("绝对误差的累计分布   |   每种方法 7,404 个方向预测",fontsize=16)
    fig.legend(handles=[key(m) for m in order],loc="outside lower center",ncols=6,frameon=False)
    save(fig,"03_error_distribution.png")
    print("rates",rates)

    # Among dates in the top quartile of observed window counts, choose the highest observed mean total.
    tz=ZoneInfo("Europe/Vienna")
    actual=d.groupby([t,"approach"]).actual.first().unstack().tz_convert(tz)
    day_stats=actual.sum(axis=1).groupby(actual.index.date).agg(["size","mean"])
    eligible=day_stats[day_stats["size"]>=day_stats["size"].quantile(.75)]
    day=eligible.sort_values(["mean","size"],ascending=False).index[0]
    start=pd.Timestamp(day,tz=tz)
    grid=pd.date_range(start,periods=96,freq="15min")
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,layout="constrained")
    for ax,arm,title in zip(axes.flat,["east","west","south","north"],["东进口","西进口","南进口","北进口"]):
        p=d[d.approach==arm].pivot(index=t,columns="model",values="predicted").tz_convert(tz).reindex(grid)
        for m in order:
            ax.plot(grid,p[m],color=color[m],ls=style[m],lw=1.8 if emphasis(m) else 1,alpha=1 if emphasis(m) else .72)
        ax.plot(grid,actual[arm].reindex(grid),color="#181a1c",lw=1.15,marker=".",ms=2.5)
        ax.set(title=title,ylabel="辆 / 15 分钟",xlim=(grid[0],grid[-1]))
        ax.xaxis.set_major_locator(HourLocator(byhour=[0,4,8,12,16,20],tz=tz))
        ax.xaxis.set_major_formatter(DateFormatter("%H:%M",tz=tz))
        ax.grid(alpha=.13)
    fig.suptitle(f"{day}   |   四进口观测车流与预测",fontsize=16)
    axes[1,0].set_xlabel("萨尔茨堡当地预测起点"); axes[1,1].set_xlabel("空白表示该时段缺少验证窗口")
    fig.legend(handles=[Line2D([],[],color="#181a1c",marker=".",label="实际车流")]+[key(m) for m in order],
               loc="outside lower center",ncols=7,frameon=False)
    save(fig,"04_case_day.png")
    print("day",day,day_stats.loc[day].to_dict(),"coverage threshold",day_stats["size"].quantile(.75))

def paired_figures(df, out):
    out.mkdir(parents=True, exist_ok=True)
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        fontManager.addfont(str(font))
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams.update({"axes.unicode_minus":False, "font.size":11, "axes.spines.top":False,
                         "axes.spines.right":False, "figure.facecolor":"white","savefig.dpi":170})
    t = "origin_timestamp_utc"
    arms = ["east","west","south","north"]
    models = ["persistence","linear","knn","tree","rf","xgb"]
    labels = ["上一时段","线性回归","KNN","单棵树","RF","XGBoost"]
    groups = df.groupby([t,"approach"])
    pair=df.pivot(index=[t,"approach"],columns="model",values="ae").join(groups[["high_volume","peak_clock"]].first())
    pair["gain"]=pair.rf-pair.xgb
    pair["day"]=pair.index.get_level_values(t).day
    subsets=["overall","high_volume","peak_clock"]
    titles=["全部时段","实际高流量","固定繁忙时段"]
    stats=[]; matrices=[]; daily=[]; sensitivity=[]
    rng=np.random.default_rng(42)
    # Resample the same contiguous UTC day blocks for all conditions and approaches.
    blocks={}
    for length in (1,3,7):
        starts=rng.integers(0,31,(20000,int(np.ceil(31/length))))
        blocks[length]=((starts[:,:,None]+np.arange(length))%31).reshape(20000,-1)[:,:31]
    for sub in subsets:
        s=pair if sub=="overall" else pair.loc[pair[sub]]
        mat=s.groupby(level="approach")[models].mean().loc[arms].T
        mat.insert(0,"all",s[models].mean())
        matrices.append(mat)
        for arm in ["all"]+arms:
            a=s if arm=="all" else s.xs(arm,level="approach")
            by=a.groupby("day").gain.agg(["sum","count"]).reindex(range(1,32),fill_value=0)
            sums,counts=by["sum"].to_numpy(),by["count"].to_numpy()
            gains=sums/np.where(counts>0,counts,np.nan)
            for length,idx in blocks.items():
                den=counts[idx].sum(axis=1)
                dist=sums[idx].sum(axis=1)[den>0]/den[den>0]
                lo,hi=np.quantile(dist,[.025,.975])
                sensitivity.append(dict(subset=sub,arm=arm,block_days=length,lo=lo,hi=hi))
                if length==3: ci=(lo,hi)
            row=dict(subset=sub,arm=arm,rf=a.rf.mean(),xgb=a.xgb.mean(),gain=a.gain.mean(),lo=ci[0],hi=ci[1],
                     wins=int((gains>0).sum()),days=int((counts>0).sum()),windows=a.index.get_level_values(t).nunique())
            stats.append(row)
            if arm=="all":
                daily.extend(dict(subset=sub,day=i+1,windows=int(counts[i]//4),gain=gains[i]) for i in range(31))
    st=pd.DataFrame(stats); dy=pd.DataFrame(daily); se=pd.DataFrame(sensitivity)
    for name,table in [("paired_summary",st),("daily_gains",dy),("block_sensitivity",se)]:
        table.to_csv(out/(name+".csv"),index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,5.2),layout="constrained",sharey=True)
    low=min(m.min().min() for m in matrices); high=max(m.max().max() for m in matrices)
    for ax,m,title in zip(axes,matrices,titles):
        im=ax.imshow(m,cmap="Blues",vmin=low,vmax=high,aspect="auto")
        ax.set(xticks=range(5),xticklabels=["合计¹","东","西","南","北"],yticks=range(6),yticklabels=labels,title=title)
        ax.tick_params(length=0)
        for r,c in np.ndindex(m.shape):
            v=m.iloc[r,c]
            ax.text(c,r,f"{v:.2f}",ha="center",va="center",color="white" if (v-low)/(high-low)>.55 else "#152c48")
    fig.suptitle("5 月验证集  |  平均绝对误差 MAE（辆 / 进口 / 15 分钟）",fontsize=16)
    fig.supxlabel("¹ 四进口等权平均。颜色越浅，误差越小。",fontsize=10)
    fig.savefig(out/"may_mae.png");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5.3),width_ratios=[1.35,1],layout="constrained")
    ax=axes[0]; overall=dy[dy.subset=="overall"]
    ax.bar(overall.day,overall.gain,color=np.where(overall.gain>0,"#19766e","#ba693e"))
    ax.axhline(0,color="#344155",lw=1)
    ax.set(title="逐日差值 · 全部时段",xlabel="5 月日期（UTC）",ylabel="RF 的 MAE − XGBoost 的 MAE",xticks=[1,5,10,15,20,25,31])
    ax=axes[1]
    for i,(sub,title) in enumerate(zip(subsets,titles)):
        r=st[(st.subset==sub)&(st.arm=="all")].iloc[0]
        ax.plot([r.lo,r.hi],[i,i],lw=3,color="#51758a")
        ax.scatter(r.gain,i,color="#163b51",s=46,zorder=2)
        ax.annotate(f"{r.gain:+.3f}",(r.gain,i),xytext=(0,10),textcoords="offset points",ha="center")
    ax.axvline(0,color="#344155",ls="--",lw=1)
    ax.set(yticks=range(3),yticklabels=titles,ylim=(2.5,-.6),xlabel="MAE 差值（辆 / 进口 / 15 分钟）",title="平均差值及 95% 配对区间")
    fig.suptitle("XGBoost 的优势在多少天出现？",fontsize=16)
    fig.supxlabel("正值表示 XGBoost 误差更小。右图以连续 3 天为块，在 5 月内配对重采样。",fontsize=10)
    fig.savefig(out/"may_stability.png");plt.close(fig)
    print(st.round(4).to_string(index=False));print(se[se.arm=="all"].round(4).to_string(index=False))
    print("worst/best days",overall.loc[[overall.gain.idxmin(),overall.gain.idxmax()]].to_dict("records"))



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1]/"results/forecast_may")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    t = "origin_timestamp_utc"
    df = pd.read_csv(args.source/"validation_predictions.csv.gz", parse_dates=[t])
    if not (df[t].dt.strftime('%Y-%m').eq('2025-05').all()):
        raise ValueError("Check failed: df[t].dt.strftime('%Y-%m').eq('2025-05').all()")
    if not (not df.duplicated([t, 'approach', 'model']).any()):
        raise ValueError("Check failed: not df.duplicated([t, 'approach', 'model']).any()")
    groups=df.groupby([t,"approach"])
    if not (groups.size().eq(6).all() and groups[['actual', 'high_volume', 'peak_clock']].nunique().eq(1).all().all()):
        raise ValueError("Check failed: groups.size().eq(6).all() and groups[['actual', 'high_volume', 'peak_clock']].nunique().eq(1).all().all()")
    if not (df[t].nunique() == 1851 and len(df) == 1851 * 4 * 6):
        raise ValueError('Check failed: df[t].nunique() == 1851 and len(df) == 1851 * 4 * 6')
    df["ae"]=(df.predicted-df.actual).abs()
    args.output.mkdir(parents=True, exist_ok=True)
    paired_figures(df, args.output)
    comparison_figures(df, args.output)
