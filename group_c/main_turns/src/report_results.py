"""Create the local group-C results overview once the training and three verified replays exist."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from calibrate import ARMS, MOVES


ARM = {"north": "北", "east": "东", "south": "南", "west": "西"}
NAME = {"fixed": "固定配时", "rf": "RF", "xgb": "XGBoost"}
GROUP = {
    "pooled": "统一比例",
    "day_type": "工作日／休息日",
    "peak_clock": "高峰／平峰",
    "both": "日型 × 高平峰",
}


def plot(out, shares, runs):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update(
        {
            "font.family": next(
                (
                    f
                    for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
                    if f in fonts
                ),
                "sans-serif",
            ),
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    colors = ("#347e86", "#81a5c8", "#e3a04e")
    levels = [
        ("workday", "peak", "工作日 · 高峰"),
        ("workday", "offpeak", "工作日 · 平峰"),
        ("restday", "peak", "休息日 · 高峰"),
        ("restday", "offpeak", "休息日 · 平峰"),
    ]
    for a, ax in zip(ARMS, axs.ravel()):
        subset = shares[
            (shares.in_arm == a) & (shares.stratification == "day_type+peak_clock")
        ].set_index(["day_type", "peak_clock"])
        label = []
        data = []
        for dt, pc, text in levels:
            label.append(text)
            data.append(
                subset.loc[(dt, pc), [m + "_pct" for m in MOVES]].to_numpy(dtype=float)
            )
        values = np.array(data)
        bottom = np.zeros(4)
        for k, (c, m) in enumerate(zip(colors, ["左转", "直行", "右转"])):
            ax.barh(
                np.arange(4), values[:, k], left=bottom, height=0.58, color=c, label=m
            )
            for j, val in enumerate(values[:, k]):
                if val >= 9:
                    ax.text(
                        bottom[j] + val / 2,
                        j,
                        f"{val:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=9,
                    )
            bottom += values[:, k]
        ax.set_yticks(np.arange(4), label)
        ax.tick_params(labelleft=True)
        ax.set_title(ARM[a] + "进口", loc="left", weight="bold")
        ax.set_xlim(0, 100)
    axs[0, 0].invert_yaxis()
    fig.suptitle(
        "奥地利主路口训练期转向比例", fontsize=18, weight="bold", x=0.10, ha="left"
    )
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        ncol=3,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.94, 0.995),
    )
    fig.text(
        0.10,
        0.035,
        "分母为同一进口、同一时段中已辨明的左转、直行、右转。日期按维也纳当地时间。",
        fontsize=10,
    )
    fig.subplots_adjust(
        left=0.16, right=0.97, top=0.89, bottom=0.12, hspace=0.38, wspace=0.4
    )
    fig.savefig(out / "training/turn_shares.png", dpi=165)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(3)
    ax.bar(x - 0.19, runs.car_wait_s, 0.38, label="车辆", color=colors[0])
    ax.bar(x + 0.19, runs.ped_wait_s, 0.38, label="行人", color=colors[2])
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3)
    ax.set_xticks(x, [NAME[m] for m in runs["mode"]])
    ax.set_ylabel("平均等待（秒）")
    ax.set_ylim(0, 1.23 * max(runs.car_wait_s.max(), runs.ped_wait_s.max()))
    ax.set_title("5 月 1 日同一批车辆和行人的等待时间", loc="left", weight="bold")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "pilot/waits.png", dpi=165)
    plt.close(fig)


def report(out):
    train = out / "training"
    pilot = out / "pilot"
    config = json.loads((train / "routing_policy.json").read_text())
    shares = pd.read_csv(train / "turn_shares.csv")
    pooled = shares.loc[shares.stratification == "pooled"].set_index("in_arm")
    cv = (
        pd.read_csv(train / "strata_month_validation.csv")
        .groupby(["in_arm", "candidate"])
        .tv_error_pp.mean()
    )
    runs = pd.read_csv(pilot / "results.csv")
    audit = out / "pilot_input_audit"
    may = json.loads((audit / "check.json").read_text())
    may_entries = pd.read_csv(audit / "2025-05-01.csv.gz")
    may_slips = pd.read_csv(audit / "2025-05-01_slip.csv")
    membership = may_slips.merge(
        may_entries[
            ["object_id", "in_arm", "classification", "out_arm", "first_out_ms"]
        ],
        on="object_id",
        how="left",
    )
    for col in ["start_ms", "end_ms", "first_in_ms", "first_out_ms"]:
        membership[col.replace("_ms", "_utc")] = pd.to_datetime(
            membership[col], unit="ms", utc=True
        )
    membership.to_csv(audit / "slip_membership.csv", index=False)
    plans = pd.read_csv(pilot / "planned_turns.csv")
    actual = (
        may_entries.groupby(["in_arm", "classification"]).size().unstack(fill_value=0)
    )
    compare = []
    for arm in ARMS:
        s = actual.loc[arm]
        p = plans.loc[plans.arm == arm]
        n = sum(s.get(m, 0) for m in MOVES)
        for m in MOVES:
            compare.append(
                dict(
                    arm=arm,
                    move=m,
                    observed_among_identifiable=s.get(m, 0),
                    identifiable=n,
                    observed_share=s.get(m, 0) / n,
                    planned=p[m].sum(),
                    planned_total=p.vehicles.sum(),
                    planned_share=p[m].sum() / p.vehicles.sum(),
                )
            )
    comparison = pd.DataFrame(compare)
    comparison.to_csv(pilot / "may_observed_vs_planned.csv", index=False)
    gap = comparison.loc[
        (comparison.observed_share - comparison.planned_share).abs().idxmax()
    ]
    move_names = {"left": "左转", "straight": "直行", "right": "右转"}
    plot(out, shares, runs)
    classifications = (
        pd.read_csv(train / "classification_totals.csv")
        .set_index("classification")
        .retained_B_entries
    )
    slip = pd.read_csv(train / "slip_passages.csv.gz")
    confirmed = slip[slip.evidence == "three_gates"]
    partial = slip[slip.evidence == "partial"]
    all_observed = pd.read_csv(train / "all_observed_vs_retained.csv")
    rate_columns = [m + "_pct" for m in MOVES]
    by_scope = all_observed.set_index(["population", "in_arm"])[rate_columns]
    scope_diff = (
        (
            by_scope.loc["all_observed_track_entries"]
            - by_scope.loc["retained_training_windows"]
        )
        .abs()
        .to_numpy()
        .max()
    )
    lines = [
        "# 主路口东西分开放行与 5 月 1 日回放",
        "",
        "## 打开回放",
        "",
        "使用 Blender 5.2.1 打开同一小时的 [固定配时](pilot/fixed/fixed_turns.blend)、[RF](pilot/rf/rf_turns.blend) 或 [XGBoost](pilot/xgb/xgb_turns.blend)。画面左上角标注 Main junction only，仿真范围为四进口主信号路口及四条人行横道。北向上，箭头显示左转、直行和右转信号，柔绿色表示让行，方灯控制行人。第 1 + 24t 帧对应仿真第 t 秒。[XGBoost 画面](pilot/xgb/preview.png)",
        "",
        "## 训练期转向比例",
        "",
        f"读取 2025 年 1 月 1 日至 4 月 30 日全部 120 个官方原始日分区，并逐日校验 SHA-256。按 A/B 组首次进口口径，在 {config['origins']:,} 个保留窗口重算 {config['reconciled_cells']:,} 个方向计数，与训练标签全部相同。共 {config['B_entries']:,} 次进口，其中 {config['matched']:,} 次可辨明为主路口左、直、右。",
        "",
        "| 进口 | B 计数 | 可配对 | 配对率 | 左转 | 直行 | 右转 | 采用的比例 | 分层相比统一比例的最大回测改善 |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for a in ARMS:
        s = pooled.loc[a]
        model = config["arms"][a]["model"]
        best_gain = cv[a, "pooled"] - cv.loc[a].drop("pooled").min()
        lines.append(
            f"| {ARM[a]} | {int(s.B_entries):,} | {int(s.matched):,} | {s.coverage_pct:.2f}% | {s.left_pct:.2f}% | {s.straight_pct:.2f}% | {s.right_pct:.2f}% | {GROUP[model]} | {best_gain:.2f} 个百分点 |"
        )
    lines += [
        "",
        f"三种转向比例均以已配对的主口通行为分母。全时段原始文件中，三线依次命中的机动车通行段共 {len(confirmed):,} 次（{confirmed.object_id.nunique():,} 个 ID），另有 {len(partial):,} 个仅能确认局部行驶的片段。保留窗口中，{int(classifications.get('entry_on_confirmed_slip', 0)):,} 次 B 首次进口位于已确认支路通行段，{int(pooled.u_turn.sum()):,} 次为同臂进出，{int(pooled.unresolved.sum()):,} 次归属未定。后者中有 {int(pooled.no_continuous_outlet.sum()):,} 次缺少同一连续轨迹的出口。渠化道是否涉及 B 组计数按具体时段判断，同一 ID 另一次主口通行可正常配对。公开数据采用中央区域相交筛选，不能由这些支路案例推算支路总流量。",
        "",
        f"{ARM[pooled.coverage_pct.idxmin()]}进口的配对率最低（{pooled.coverage_pct.min():.2f}%）。如果该进口某种转向更容易在中途丢失跟踪，已配对样本中的占比也会相应偏低。另用全日原始进口事件重算总体比例，四个进口共十二个比例与 B 组保留窗口之间的最大绝对差为 {scope_diff:.2f} 个百分点。",
        "",
        "[未找到连续出口的逐车明细](training/unmatched_outlets.csv.gz)保留每辆车的 ID、首次进口和时间。独立的[渠化道明细](training/slip_passages.csv.gz)逐段标明 B 组首次进口发生在该段之前、之中、之后，或该 ID 没有保留的进口事件。",
        "",
        "每个候选事件从整条稳定跟踪记录的首次进口开始，检查同一 ID 在 240 秒内的第一个连续出口、内侧斑马线围合的主口区域、运动方向及机动车类别。超过 1 秒的缺口或明显位置跳变截断通行。掉头候选、渠化道及未定记录保留在明细中。",
        "",
        "工作日为维也纳当地周一至周五且非法定假日，休息日包含周末和法定假日，另表列出纯周末及落在平日的假日。高峰按训练期四进口总量均值最高的前 20% 当地时刻档定义，完整训练期每档至少 30 个窗口。另列实际总量达到训练期第 80 百分位的切片，仅作描述。",
        "",
        "以 2、3、4 月逐月回测，每次只用更早月份计算时刻档和比例。每个进口比较统一、按日型、按高平峰、两者交叉四种口径。将各窗口左、直、右车辆数绝对误差之和除以二，累加后再除以该月可配对的总数。本实验预先选定的分层条件是月均误差改善至少 0.50 个百分点，且至少两个月改善。",
        "",
        "[分层图](training/turn_shares.png) · [分层比例与覆盖率](training/turn_shares.csv) · [所有观测进口与保留窗口的差异](training/all_observed_vs_retained.csv) · [滚动回测](training/strata_month_validation.csv) · [冻结的转向规则](training/routing_policy.json) · [窗口计数](training/window_counts.csv.gz) · [逐事件核查](training/training_entry_ledger.csv.gz) · [支路通行段](training/slip_passages.csv.gz) · [各分类计数](training/classification_totals.csv) · [原始分区及校验值](training/source_days.csv)",
        "",
        "## 三方案的同车同行人实验",
        "",
        f"2025 年 5 月 1 日 07:45–08:45 UTC（当地 09:45–10:45），种子 42。用独立验证日的轨迹核对 16 个进口窗口，共 {may['B_entries']} 次 B 首次进口，{may['classification'].get('entry_on_confirmed_slip', 0)} 次发生在已确认外侧支路段。保留原实验全部车辆 ID、车型、出发时刻、进口及完整的行人需求文件。转向使用冻结的训练期分布和最大余数法取整，在各进口各窗口内按独立种子打乱车号。模拟车的 ID 属于合成需求，与实测轨迹 ID 不一一对应。五月出口只用于独立核查。",
        "",
        f"这四个窗口均为奥地利劳动节的当地平峰。该小时实测主路口可辨认 {sum(may['classification'].get(m, 0) for m in MOVES)} 次转向，余下 {may['B_entries'] - sum(may['classification'].get(m, 0) for m in MOVES)} 次保留进口计数。仿真的 {may['B_entries']} 辆车均按训练比例分配目的出口，以保持原有到达需求。",
        "",
        f"这一小时训练比例与实测的最大差异出现在{ARM[gap.arm]}进口{move_names[gap.move]}。实测可辨认车辆中有 {int(gap.observed_among_identifiable)}/{int(gap.identifiable)} 辆（{100 * gap.observed_share:.2f}%），仿真分配 {int(gap.planned)}/{int(gap.planned_total)} 辆（{100 * gap.planned_share:.2f}%）。三种配时的比较均基于这份共同的模拟转向需求。",
        "",
        "| 方案 | 计划车辆 | 已入网 | 已见目标出口 | 已完成 | 车均等待（秒） | 人均等待（秒） | 已离开斑马线 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs.itertuples(index=False):
        lines.append(
            f"| {NAME[r.mode]} | {r.cars} | {r.cars_inserted} | {r.cars_reached_exit} | {r.cars_arrived} | {r.car_wait_s:.2f} | {r.ped_wait_s:.2f} | {r.ped_cleared}/{r.persons} |"
        )
    by_mode = runs.set_index("mode")
    rank = by_mode.sort_values("car_wait_s")
    lines += [
        "",
        f"本小时车均等待最低的是 {NAME[rank.index[0]]}。与次低的 {NAME[rank.index[1]]} 相差 {rank.car_wait_s.iloc[1] - rank.car_wait_s.iloc[0]:.2f} 秒。三套回放共用行人准入时刻，行人等待均值为 {by_mode.loc['fixed', 'ped_wait_s']:.2f} 秒。",
        "",
        "每个进口共用一条机动车道。每个 90 秒周期依次放行西进口、东进口、南北进口，每次机动车绿灯后有 3 秒黄灯和 3 秒全红。第 74–80 秒准许行人进入斑马线，随后清空 9 秒。固定方案从两个 31 秒轴向预算出发，东西预算扣除新增的 6 秒切换后，分为西 19 秒、东 6 秒，南北绿灯为 31 秒。RF 和 XGBoost 按各轴较大的进口预测量分配预算，每轴至少 20 秒。三种方案都按相同的 1–4 月东、西进口总数分配可用东西绿灯。[训练期进口数](training/turn_shares.csv) · [各窗口配时](pilot/plans.csv)",
        "",
        "西、东进口轮流放行，南北进口同时放行时左转让对向直行和右转先走。每个方案逐秒核对 16 个实际灯态，独立检查东西是否同时亮绿或黄、行人准入时刻、车辆驶入路口及目标出口、行人过街、车身与横道的重叠和仿真碰撞。车均等待包括路内停驶和排队入网，以全体计划车辆为分母，统计到第 3600 秒，并与逐车轨迹核对。人均等待从到达路缘起，计至进入斑马线或观察截止，以全部 217 人为分母。每份 Blender 文件重新打开后全量核对灯色、采样位置、车辆朝向和可见时间。",
        "",
        "[等待对比图](pilot/waits.png) · [三方案指标与需求哈希](pilot/results.csv) · [各窗口配时](pilot/plans.csv) · [各窗口计划转向](pilot/planned_turns.csv) · [验证日实测与模拟转向占比](pilot/may_observed_vs_planned.csv) · [验证日核查](pilot_input_audit/check.json) · [该小时支路轨迹及其首次进口](pilot_input_audit/slip_membership.csv)",
        "",
        "各方案目录中的 actual_turns.csv、vehicle_events.csv、pedestrian_events.csv、directions.csv 分别给出实际出口、逐车等待、逐人过街、各进口队列和等待。checks.json 保存 SUMO 核查结果，blender_check.json 保存重新打开动画后的核验误差。scene/priority.tll.xml 用于在编译路网时保留内部车道的让行关系。路网的默认运行灯程位于 scene/junction.net.xml，每个回放的 control.add.xml 给出该次配时，tls.xml 记录实际灯色。",
        "",
        "## 复现",
        "",
        "从本目录执行以下命令。REPO 指向仓库根目录，RAW 和 CACHE 分别指向本地训练轨迹及可续跑的逐日结果。使用含 NumPy、pandas、matplotlib 的 Python 3.11+，SUMO 1.28.0 和 Blender 5.2.1。SUMO_HOME 指向含 bin 的安装目录。写出结果时使用新目录。",
        "",
        "```text",
        "python src/fetch_train.py REPO RAW",
        "python src/train_passages.py REPO RAW CACHE",
        "python src/calibrate.py REPO CACHE NEW/training",
        "python src/fetch_train.py REPO MAY_RAW --pilot",
        "python src/train_passages.py REPO MAY_RAW NEW/pilot_input_audit --pilot-hour",
        "python src/pilot.py REPO NEW/training/routing_policy.json NEW",
        "blender -b REPO/group_c/blender/templates/xgb_straight.blend --python-exit-code 1 -P src/blender_turns.py -- bake NEW/pilot/xgb",
        "blender -b NEW/pilot/xgb/xgb_turns.blend --python-exit-code 1 -P src/blender_turns.py -- verify NEW/pilot/xgb",
        "```",
        "",
        "固定配时和 RF 使用同一场景模板，将命令末尾方案目录及所验证的文件名改为 fixed 和 rf。三个回放核验完成后运行 `python src/report_results.py NEW`。",
        "",
        "轨迹与围栏来自 Steinmaßl、Rehrl、Vornberger 发布的奥地利 SIT-PET v1.1，CC BY 4.0。[数据与许可](https://zenodo.org/records/19231310) · [数据论文](https://doi.org/10.3390/data11040068) · [SUMO 灯态与让行](https://sumo.dlr.de/docs/Simulation/Traffic_Lights.html#interaction_between_signal_plans_and_right-of-way_rules)",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    report(p.parse_args().out)
