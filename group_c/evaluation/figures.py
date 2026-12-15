"""The four report figures, all on one scale: average wait per vehicle in seconds.

  python -m group_c.evaluation.figures

Reads results/ (written by the four analyze stages) and writes figures/:
  fig1_hourly_wait.png   June, by hour of day, weekdays vs weekends
  fig2_ablation.png      four schemes (ablation)
  fig3_sensitivity.png   traffic volume scaled from -20% to +30%
  fig4_robustness.png    six random seeds on 100 sampled hours
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from group_c.evaluation.common import FIGURES, RESULTS

COLOR = {"svr_xgb": "#2a78d6", "fixed_a0": "#eb6834", "xgb_prop": "#1baf7a", "svr_persistence": "#eda100"}
NAME = {"svr_xgb": "Our method", "fixed_a0": "Original timing", "xgb_prop": "XGBoost only", "svr_persistence": "SVR only"}
SAVED, INK, MUTED, GRID = "#cde2fb", "#0b0b0b", "#52514e", "#e4e3df"
Y_WAIT = "Average wait per vehicle (s)"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#8a8984", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "ytick.left": False, "legend.frameon": False, "lines.linewidth": 2.2, "lines.markersize": 6,
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


def horizontal(ax):
    """Value axis along x: vertical grid lines, no y ticks."""
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(axis="y", length=0)
    ax.spines["bottom"].set_visible(False)


def fig1_hourly():
    t = pd.read_csv(RESULTS / "june_by_hour.csv")
    t = t[t.hours >= 3]                                   # skip clock hours with fewer than 3 test hours
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, layout="constrained")
    for ax, day_type, title in zip(axes, ["weekday", "weekend_holiday"], ["Weekdays", "Weekends & holidays"]):
        s = t[t.day_type == day_type].sort_values("hour")
        ax.fill_between(s.hour, s.ours_s_per_car, s.base_s_per_car, color=SAVED, lw=0, label="Time saved")
        ax.plot(s.hour, s.base_s_per_car, color=COLOR["fixed_a0"], marker="o", label=NAME["fixed_a0"])
        ax.plot(s.hour, s.ours_s_per_car, color=COLOR["svr_xgb"], marker="o", label=NAME["svr_xgb"])
        peak = s.loc[(s.base_s_per_car - s.ours_s_per_car).idxmax()]
        ax.annotate(f"{int(peak.hour)}:00 {peak.base_s_per_car:.0f}→{peak.ours_s_per_car:.0f}",
                    xy=(peak.hour, peak.base_s_per_car), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=10, color=INK)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK)
        ax.set_xticks(range(7, 24, 2), [f"{h}:00" for h in range(7, 24, 2)])
        ax.set_xlim(6.5, 23.5)
    axes[0].set_ylabel(Y_WAIT)
    axes[0].set_ylim(0, 160)
    axes[1].legend(loc="upper right", fontsize=10)
    save(fig, "fig1_hourly_wait")


def fig2_ablation():
    t = pd.read_csv(RESULTS / "ablation_wait.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    horizontal(ax)
    y = range(len(t))[::-1]
    for yi, (scheme, r) in zip(y, t.iterrows()):
        ax.barh(yi, r.wait_per_car, height=0.6, color=COLOR[scheme])
        cut = f"  −{r.reduction_pct:.0f}%" if r.reduction_pct > 0 else ""
        ax.text(r.wait_per_car + 1.2, yi, f"{r.wait_per_car:.1f}{cut}", va="center", color=INK)
    ax.set_yticks(list(y), [NAME[s] for s in t.index], color=INK)
    ax.set_xlim(0, 120)
    ax.set_xlabel(Y_WAIT)
    save(fig, "fig2_ablation")


def fig3_sensitivity():
    t = pd.read_csv(RESULTS / "sensitivity_demand.csv")
    labels = {0.8: "−20%", 0.9: "−10%", 1.0: "Actual", 1.1: "+10%", 1.2: "+20%", 1.3: "+30%"}
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.fill_between(t.scale, t.ours_s_per_car, t.base_s_per_car, color=SAVED, lw=0, label="Time saved")
    for scheme, col, dy in (("fixed_a0", "base_s_per_car", 6), ("svr_xgb", "ours_s_per_car", -12)):
        ax.plot(t.scale, t[col], color=COLOR[scheme], marker="o", label=NAME[scheme])
        for x, v in zip(t.scale, t[col]):
            ax.text(x, v + dy, f"{v:.0f}", ha="center", fontsize=10, color=INK)
    ax.set_xticks(t.scale, [labels[s] for s in t.scale], color=INK)
    ax.set_xlabel("Change in traffic volume")
    ax.set_ylabel(Y_WAIT)
    ax.set_ylim(0, 215)
    ax.legend(loc="upper left", fontsize=10)
    save(fig, "fig3_sensitivity")


def fig4_robustness():
    t = pd.read_csv(RESULTS / "robustness_seeds.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    horizontal(ax)
    y = list(range(len(t)))[::-1]
    for yi, (variant, r) in zip(y, t.iterrows()):
        first = yi == y[0]
        ax.plot([r.ours_s_per_car, r.base_s_per_car], [yi, yi], color=GRID, lw=3, zorder=1)
        ax.scatter(r.base_s_per_car, yi, s=70, color=COLOR["fixed_a0"], zorder=2, label=NAME["fixed_a0"] if first else None)
        ax.scatter(r.ours_s_per_car, yi, s=70, color=COLOR["svr_xgb"], zorder=2, label=NAME["svr_xgb"] if first else None)
        ax.text(r.base_s_per_car + 1.5, yi, f"{r.base_s_per_car:.1f}", va="center", fontsize=10, color=INK)
        ax.text(r.ours_s_per_car - 1.5, yi, f"{r.ours_s_per_car:.1f}", va="center", ha="right", fontsize=10, color=INK)
    ax.set_yticks(y, ["Original seed" if v == "seed0" else f"Seed {v[4:]}" for v in t.index], color=INK)
    ax.set_xlim(40, 110)
    ax.set_ylim(-0.6, len(t) + 0.2)
    ax.set_xlabel(Y_WAIT)
    ax.legend(loc="upper center", ncol=2, fontsize=10, bbox_to_anchor=(0.5, 1.02))
    save(fig, "fig4_robustness")


if __name__ == "__main__":
    fig1_hourly()
    fig2_ablation()
    fig3_sensitivity()
    fig4_robustness()
