"""Figures for the paired RF/XGBoost comparison and directional queue and waiting measures."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCHEME = {
    "fixed": ("固定配时", "#78838c"),
    "rf": ("RF", "#267598"),
    "xgb": ("XGBoost", "#c65e29"),
}
PERIOD = {"peak": "车流高峰", "regular": "车流平峰", "high_ped": "高人流"}
ARMS = {"north": "北", "east": "东", "south": "南", "west": "西"}


def bars(out, frame, dimensions, titles, columns, units, figure_title, foot, filename):
    k = len(columns)
    fig, axes = plt.subplots(1, k, figsize=(6 * k, 4.7))
    x = np.arange(len(dimensions))
    for ax, title, col, unit in zip(axes, titles, columns, units):
        maxval = 0.0
        for i, (mode, (label, color)) in enumerate(SCHEME.items()):
            y = frame[frame["mode"] == mode].loc[list(dimensions), col].values
            maxval = max(maxval, max(y))
            b = ax.bar(x + 0.255 * (i - 1), y, 0.23, label=label, color=color)
            labels = [
                f"{v:.0f}" if col == "car_mean_wait_s" and v >= 100 else f"{v:.1f}"
                for v in y
            ]
            ax.bar_label(b, labels=labels, padding=3, fontsize=8)
        ax.set_xticks(x, list(dimensions.values()))
        ax.set_ylim(0, max(1.0, maxval * 1.19))
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=10)
        ax.set_ylabel(unit)
        ax.grid(axis="y", color="#dbe1e4", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.margins(x=0.07)
    fig.suptitle(figure_title, x=0.065, y=0.98, ha="left", size=17, weight="bold")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.98, 1.0),
        frameon=False,
    )
    fig.text(0.065, 0.035, foot, fontsize=9, color="#3c464c")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.18, wspace=0.25)
    fig.savefig(out / filename, dpi=165, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def figures(out, summary, arms, pairs, hours, pilot_delta):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update(
        {
            "font.family": next(
                (
                    s
                    for s in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
                    if s in fonts
                ),
                "sans-serif",
            ),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
        }
    )
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    bars(
        figures,
        summary.set_index("scope"),
        PERIOD,
        ["车辆等待", "行人路缘等待"],
        ["car_wait_s", "ped_wait_s"],
        ["秒／辆", "秒／人"],
        "三类时段的人车等待",
        "各类各有 4 个小时，每小时 10 个种子。柱高为各次仿真均值的等权平均。",
        "period_waits.png",
    )
    directional = arms[arms.scope == "all"].set_index("arm")
    bars(
        figures,
        directional,
        ARMS,
        ["进口车辆等待", "同侧横道人均等待"],
        ["car_mean_wait_s", "ped_mean_wait_s"],
        ["秒／辆", "秒／人"],
        "四个方向的人车等待",
        "车辆等待包含入网延迟。行人等待从到达路缘开始。均按小时和种子等权。",
        "direction_waits.png",
    )
    bars(
        figures,
        directional,
        ARMS,
        ["路内平均排队", "路内队列 P95", "平均等待入网"],
        ["mean_queue", "p95_queue", "mean_awaiting_insertion"],
        ["辆", "辆", "辆"],
        "四个进口的排队与入网积压",
        "路内队列逐秒统计进口停驶车辆。P95 先在每次运行内计算，再取均值。最右图单列尚未进入路网的车辆。",
        "direction_queues.png",
    )
    metric = "car_rf_minus_xgb_s"
    fi, ax = plt.subplots(figsize=(10, 7.1))
    ordered = pd.concat(
        [hours.loc[hours.group == g].sort_values("hour_utc") for g in PERIOD]
    )
    ylabels = []
    palette = {"peak": "#21647f", "regular": "#526e60", "high_ped": "#8a5a60"}
    for i, row in enumerate(ordered.itertuples(index=False)):
        vs = pairs[pairs.hour_utc == row.hour_utc].sort_values("seed")
        color = palette[row.group]
        ys = i + np.linspace(-0.15, 0.15, len(vs))
        ax.hlines(
            i,
            vs[metric].min(),
            vs[metric].max(),
            color=color,
            linewidth=1.1,
            alpha=0.65,
        )
        ax.scatter(
            vs[metric],
            ys,
            facecolors="white",
            edgecolors=color,
            s=24,
            linewidths=0.8,
            zorder=2,
        )
        ax.scatter(row.delta_mean_s, i, marker="D", s=43, color=color, zorder=3)
        ylabels.append(
            PERIOD[row.group]
            + "    "
            + pd.Timestamp(row.hour_local).strftime("%m-%d %H:%M")
        )
    for y in [3.5, 7.5]:
        ax.axhline(y, color="#dbe1e4", lw=0.8)
    ax.axvline(0, color="#333b3f", lw=1.15)
    mx = max(0.5, float(pairs[metric].abs().max()) * 1.09)
    ax.set_xlim(-mx, mx)
    ax.set_ylim(11.55, -0.55)
    ax.set_yticks(np.arange(12), ylabels)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.set_xlabel("车均等待差（秒／辆）　← RF 等待较短　　　　XGBoost 等待较短 →")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(
        "RF 与 XGBoost 的逐时段车均等待差",
        loc="left",
        fontsize=17,
        weight="bold",
        pad=30,
    )
    ax.legend(
        handles=[
            Line2D(
                [], [], marker="o", mfc="white", mec="#465463", ls="", label="一个种子"
            ),
            Line2D([], [], marker="D", color="#465463", ls="", label="十种子均值"),
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1.005),
        frameon=False,
        ncol=2,
    )
    fi.text(
        0.02,
        0.026,
        f"日期及时间采用奥地利当地时间。竖线表示两方案相同。5 月 1 日先导实验的差值为 {pilot_delta:+.2f} 秒。",
        fontsize=9,
        color="#3c464c",
    )
    fi.subplots_adjust(left=0.26, right=0.97, top=0.87, bottom=0.14)
    fi.savefig(
        figures / "paired_rf_xgb.png", dpi=175, bbox_inches="tight", pad_inches=0.18
    )
    plt.close(fi)
