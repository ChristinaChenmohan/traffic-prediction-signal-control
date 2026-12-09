"""Validate the four published SIT-PET EDA tables and render five figure groups."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


APPROACHES = ("north", "east", "south", "west")
TURNS = ("left", "straight", "right")
TURN_COLORS = ("#18766e", "#315995", "#bc5f29")
METHODS = {
    "inferred_east_outlet": "Short tail toward east exit",
    "observed_after_short_gap": "Short observation gap",
    "observed_after_isolated_jump": "Isolated position jump",
}
METHOD_COLORS = ("#18766e", "#bc5f29", "#725ba1")
DAY_TYPES = ("Weekday", "Weekend", "Public holiday")
DAY_COLORS = ("#315995", "#bc5f29", "#725ba1")
MIN_WINDOWS = 10
MIN_COVERAGE = 0.50
PAPER = "#f8f8f4"
INK = "#172c3c"
MUTED = "#4b5a63"
GRID = "#d9dedc"
LOW_SUPPORT = "#e3e5e5"
HERE = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.facecolor": PAPER,
    "axes.labelcolor": INK,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": GRID,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "legend.frameon": False,
})


def window_table(traffic):
    """Keep one row per UTC window after verifying the repeated fields."""
    stamp = "entry_bin_utc"
    fields = [
        "month_utc", "hour_local", "minute_local", "weekday_local",
        "is_weekend_local", "is_public_holiday", "vehicle_coverage_ok",
        "pedestrian_coverage_complete",
    ]
    grouped = traffic.groupby(stamp)
    if (
        set(traffic.approach) != set(APPROACHES)
        or traffic.duplicated([stamp, "approach"]).any()
        or not grouped.size().eq(len(APPROACHES)).all()
        or not grouped[fields].nunique(dropna=False).eq(1).to_numpy().all()
    ):
        raise ValueError("Expected four distinct approaches with matching window metadata.")

    windows = traffic.drop_duplicates(stamp)[[stamp, *fields]].copy()
    times = pd.to_datetime(windows[stamp], utc=True).sort_values()
    if not times.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("The UTC time grid has a gap or a non-quarter-hour interval.")

    windows["both_coverage_ok"] = (
        windows.vehicle_coverage_ok & windows.pedestrian_coverage_complete
    )
    windows["vehicle_missing"] = ~windows.vehicle_coverage_ok
    windows["local_slot"] = windows.hour_local * 4 + windows.minute_local // 15
    windows["day_type"] = np.select(
        [windows.is_public_holiday, windows.is_weekend_local],
        ["Public holiday", "Weekend"],
        default="Weekday",
    )
    return windows


def validate_tables(traffic, windows, availability, coverage, repairs):
    passed = traffic.vehicle_coverage_ok
    counts = traffic[list(TURNS)]
    if counts.loc[passed].isna().to_numpy().any() or counts.loc[~passed].notna().to_numpy().any():
        raise ValueError("Published turn counts must be present exactly in valid vehicle windows.")
    if not (
        traffic.inlet_events.eq(traffic.classified_after + traffic.unresolved_after + traffic.u_turn)
        & traffic.classified_before.eq(traffic.classified_after - traffic.approved_repairs)
    ).all():
        raise ValueError("The approach-level turn accounting does not balance.")

    flags = ["vehicle_coverage_ok", "vehicle_missing", "pedestrian_coverage_complete", "both_coverage_ok"]
    monthly_windows = windows.groupby("month_utc")[flags].sum().add_suffix("_windows")
    monthly_windows["expected_windows"] = windows.groupby("month_utc").size()
    monthly_windows.loc["all"] = monthly_windows.sum()
    published_windows = availability.set_index("month_utc")[monthly_windows.columns]
    pd.testing.assert_frame_equal(monthly_windows.sort_index(), published_windows.sort_index())
    for flag in ("vehicle_coverage_ok", "pedestrian_coverage_complete", "both_coverage_ok"):
        rate = 100 * availability[f"{flag}_windows"] / availability.expected_windows
        np.testing.assert_allclose(rate, availability[f"{flag}_pct"], atol=1e-8, rtol=0)

    fields = ["inlet_events", "classified_before", "classified_after", "approved_repairs"]
    detail = traffic.groupby(["month_utc", "approach"], as_index=False)[fields].sum()
    by_month = detail.groupby("month_utc", as_index=False)[fields].sum().assign(approach="all")
    by_arm = detail.groupby("approach", as_index=False)[fields].sum().assign(month_utc="all")
    total = detail[fields].sum().to_frame().T.assign(month_utc="all", approach="all")
    keys = ["month_utc", "approach"]
    expected = pd.concat([detail, by_month, by_arm, total]).set_index(keys).sort_index()
    published = coverage.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(expected, published[fields])
    before = 100 * published.classified_before / published.inlet_events
    after = 100 * published.classified_after / published.inlet_events
    np.testing.assert_allclose(before, published.coverage_before_pct, atol=1e-8, rtol=0)
    np.testing.assert_allclose(after, published.coverage_after_pct, atol=1e-8, rtol=0)
    np.testing.assert_allclose(after - before, published.coverage_gain_pp, atol=1e-8, rtol=0)
    if set(repairs.repair_method) != set(METHODS) or not repairs.turn.isin(TURNS).all():
        raise ValueError("The repair table contains unexpected methods or turn labels.")
    repair_totals = repairs.rename(columns={"entry_arm": "approach"}).groupby(keys).approved_repairs.sum()
    expected_repairs = detail.set_index(keys).approved_repairs
    pd.testing.assert_series_equal(
        repair_totals.reindex(repair_totals.index.union(expected_repairs.index), fill_value=0).sort_index(),
        expected_repairs.sort_index(),
    )


def figure(title, subtitle, size, source, note):
    fig = plt.figure(figsize=size, facecolor=PAPER)
    fig.text(0.08, 0.955, title, fontsize=22, fontweight="bold", va="top")
    fig.text(0.081, 0.895, subtitle, color=MUTED, fontsize=11, va="top")
    fig.text(0.081, 0.064, note, color=MUTED, fontsize=9, va="top")
    fig.text(0.081, 0.035, source, color=MUTED, fontsize=8.5, va="top")
    return fig


def month_names(values):
    return pd.to_datetime(values, format="%Y-%m").strftime("%b")


def plot_availability(windows, availability):
    total = availability.set_index("month_utc").loc["all"]
    fig = figure(
        "Observation window availability",
        f"SIT-PET · Jan–Jun 2025  |  {total.vehicle_coverage_ok_windows:,.0f} of "
        f"{total.expected_windows:,.0f} UTC windows passed vehicle checks ({total.vehicle_coverage_ok_pct:.2f}%).",
        (13, 6.1),
        "Sources: window_availability_monthly.csv and traffic_by_approach_15min.csv",
        "Monthly labels show vehicle availability. Each UTC window is counted once across the four approaches.",
    )
    grid = fig.add_gridspec(1, 2, left=0.081, right=0.955, bottom=0.19, top=0.78,
                           width_ratios=(1, 1.4), wspace=0.30)
    left = fig.add_subplot(grid[0])
    monthly = availability.loc[availability.month_utc.ne("all")]
    series = [
        ("vehicle_coverage_ok_pct", "Vehicles", "#315995"),
        ("pedestrian_coverage_complete_pct", "Pedestrians", "#bc5f29"),
        ("both_coverage_ok_pct", "Both", "#18766e"),
    ]
    x = np.arange(len(monthly))
    for offset, (field, label, color) in zip((-0.23, 0, 0.23), series):
        left.bar(x + offset, monthly[field], width=0.22, color=color, label=label)
    left.set(title="Monthly coverage", xticks=x, xticklabels=month_names(pd.Index(monthly.month_utc)),
             ylim=(0, 100), ylabel="Valid windows (%)")
    for index, rate in enumerate(monthly.vehicle_coverage_ok_pct):
        left.text(index, rate + 2.1, f"{rate:.1f}%", ha="center", fontsize=8.5)
    left.set_yticks(np.arange(0, 101, 20))
    left.grid(axis="y")
    left.legend(loc="upper center", ncols=3, fontsize=8.5)

    right = fig.add_subplot(grid[1])
    heat = windows.groupby(["weekday_local", "hour_local"]).vehicle_coverage_ok.mean().unstack()
    heat = heat.reindex(index=range(7), columns=range(24)) * 100
    cmap = LinearSegmentedColormap.from_list("coverage", ["#f0eee8", "#aad2c4", "#1b7568", "#133b42"])
    image = right.imshow(heat, vmin=0, vmax=100, cmap=cmap, aspect="auto")
    right.set(title="Vehicle coverage by local weekday and hour",
              xlabel="Europe/Vienna local hour")
    right.set_xticks(range(0, 24, 2), [f"{hour:02d}" for hour in range(0, 24, 2)])
    right.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    daily_color = fig.colorbar(image, ax=right, pad=0.027, fraction=0.048, ticks=[0, 25, 50, 75, 100])
    daily_color.ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    daily_color.outline.set_visible(False)
    return fig


def plot_turns(valid):
    n_windows = valid.entry_bin_utc.nunique()
    amounts = valid.groupby("approach")[list(TURNS)].sum().reindex(APPROACHES)
    shares = 100 * amounts.div(amounts.sum(axis=1), axis=0)
    fig = figure(
        "Turning movements by approach",
        f"SIT-PET · Jan–Jun 2025  |  {n_windows:,} valid 15-minute windows per approach, including observed zeros.",
        (13, 7.4),
        "Source: traffic_by_approach_15min.csv · left, straight and right where vehicle_coverage_ok is True",
        f"North right accounted for {amounts.at['north', 'right']:,.0f} records "
        f"({shares.at['north', 'right']:.3f}% of classified North traffic). "
        "A channelized lane branches off upstream of the observation point.",
    )
    grid = fig.add_gridspec(1, 2, left=0.145, right=0.955, bottom=0.165, top=0.80,
                           width_ratios=(1.18, 1), wspace=0.33)
    left, right = (fig.add_subplot(cell) for cell in grid)

    positions, labels = [], []
    for arm_index, arm in enumerate(APPROACHES):
        for movement_index, (turn, color) in enumerate(zip(TURNS, TURN_COLORS)):
            spot = arm_index * 3.7 + movement_index
            values = valid.loc[valid.approach.eq(arm), turn]
            p10, q1, median, q3, p90 = values.quantile([0.10, 0.25, 0.50, 0.75, 0.90])
            left.hlines(spot, p10, p90, color=color, linewidth=1.4)
            left.hlines(spot, q1, q3, color=color, linewidth=5.5)
            left.scatter(median, spot, s=26, color=PAPER, edgecolors=color, linewidths=1.25, zorder=4,
                         clip_on=False)
            positions.append(spot)
            labels.append(f"{arm.title()} · {turn}")
    left.set(title="Distribution by movement", xlabel="Vehicles per 15-minute window")
    left.set_yticks(positions, labels)
    left.set_ylim(positions[-1] + 0.69, -0.7)
    left.set_xlim(left=-0.5)
    left.grid(axis="x")
    left.text(0, -0.12, "Median dot   |   Middle 50% thick line   |   10th–90th percentile thin line",
              transform=left.transAxes, color=MUTED, fontsize=8.5)

    stacked = np.zeros(len(APPROACHES))
    for turn, color in zip(TURNS, TURN_COLORS):
        widths = shares[turn].to_numpy()
        right.barh(APPROACHES, widths, left=stacked, height=0.58, color=color, label=turn.title())
        for row, (start, width) in enumerate(zip(stacked, widths)):
            if width >= 8:
                right.text(start + width / 2, row, f"{width:.0f}%", color="white", ha="center", va="center",
                           fontsize=9, fontweight="bold")
        stacked += widths
    right.set(title="Share of classified movements", xlabel="Share within approach (%)", xlim=(0, 100))
    right.set_yticks(range(len(APPROACHES)), [name.title() for name in APPROACHES])
    right.set_ylim(len(APPROACHES) - 0.2, -0.8)
    right.grid(axis="x")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncols=3, fontsize=9)
    return fig


def plot_profiles(valid, windows):
    sample_grid = pd.MultiIndex.from_product([DAY_TYPES, range(96)], names=["day_type", "local_slot"])
    sample = windows.groupby(["day_type", "local_slot"]).vehicle_coverage_ok.agg(["sum", "size"])
    sample = sample.reindex(sample_grid, fill_value=0)
    eligible = (sample["sum"].ge(MIN_WINDOWS) & sample["sum"].ge(MIN_COVERAGE * sample["size"])).unstack(0)
    weekdays, weekends = DAY_TYPES[:2]
    low = ~eligible[[weekdays, weekends]].all(axis=1).to_numpy()
    low_edges = np.diff(np.r_[False, low, False].astype(int))
    low_intervals = list(zip(np.flatnonzero(low_edges == 1) / 4, np.flatnonzero(low_edges == -1) / 4))
    grouped = valid.groupby(["approach", "day_type", "local_slot"])[list(TURNS)]
    quantiles = [grouped.quantile(q) for q in (0.25, 0.50, 0.75)]
    x = np.arange(96) / 4

    fig = figure(
        "Daily traffic profiles",
        "SIT-PET · Jan–Jun 2025  |  Local quarter-hour median and interquartile range for each observed movement.",
        (14, 11.6),
        "Source: traffic_by_approach_15min.csv · valid classified counts and local calendar fields",
        f"Gray marks a slot with fewer than {MIN_WINDOWS} valid windows or under {MIN_COVERAGE:.0%} coverage "
        "for either group. That group's profile is omitted there.",
    )
    grid = fig.add_gridspec(5, 3, left=0.112, right=0.955, top=0.82, bottom=0.145,
                           height_ratios=(1, 1, 1, 1, 0.98), hspace=0.43, wspace=0.21)
    legend = [Line2D([0], [0], color=color, lw=2, label=name)
              for name, color in zip(DAY_TYPES[:2], DAY_COLORS[:2])]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.077, 0.873), ncols=2, fontsize=10)
    fig.text(0.025, 0.515, "Vehicles per 15-minute window", rotation=90, ha="center", va="center", color=MUTED)
    for column, turn in enumerate(TURNS):
        axes = []
        high = 0
        for row, arm in enumerate(APPROACHES):
            ax = fig.add_subplot(grid[row, column])
            axes.append(ax)
            if row == 0:
                ax.set_title(turn.title(), pad=7)
            if column == 0:
                ax.set_ylabel(arm.title(), rotation=0, labelpad=26, va="center", fontweight="bold")
            for start, stop in low_intervals:
                ax.axvspan(start, stop, color=LOW_SUPPORT, linewidth=0, zorder=0)
            for day, color in zip(DAY_TYPES[:2], DAY_COLORS[:2]):
                slots = pd.MultiIndex.from_product([[arm], [day], range(96)], names=quantiles[0].index.names)
                q1, median, q3 = (
                    table[turn].reindex(slots).where(eligible[day].to_numpy()).to_numpy()
                    for table in quantiles
                )
                high = max(high, np.nanmax(q3, initial=0))
                ax.fill_between(x, q1, q3, color=color, alpha=0.18, linewidth=0)
                ax.plot(x, median, color=color, linewidth=1.65)
            ax.set_xlim(0, 24)
            ax.set_xticks(range(0, 25, 6), [f"{hour:02d}:00" for hour in range(0, 25, 6)])
            ax.tick_params(axis="x", labelbottom=row == len(APPROACHES) - 1)
            ax.grid(axis="y")
        for ax in axes:
            ax.set_ylim(0, max(1, high * 1.10))

    support = fig.add_subplot(grid[4, :])
    for day, color in zip(DAY_TYPES, DAY_COLORS):
        support.plot(x, sample.loc[day, "sum"], color=color, linewidth=1.5, label=day)
    support.set(title="Valid windows per local quarter-hour", ylabel="Windows",
                xlabel="Europe/Vienna local time", xlim=(0, 24), ylim=(0, sample["sum"].max() * 1.42))
    support.set_xticks(range(0, 25, 3), [f"{hour:02d}:00" for hour in range(0, 25, 3)])
    support.legend(loc="upper right", ncols=3, fontsize=9)
    support.grid(axis="y")
    return fig


def plot_coverage(coverage):
    totals = coverage.loc[coverage.month_utc.eq("all")].set_index("approach")
    all_arms = totals.loc["all"]
    fig = figure(
        "Turn classification coverage before and after repair",
        f"SIT-PET · Jan–Jun 2025  |  All approaches: {all_arms.coverage_before_pct:.2f}% to "
        f"{all_arms.coverage_after_pct:.2f}% (+{all_arms.coverage_gain_pp:.2f} percentage points).",
        (12.5, 7.6),
        "Source: coverage_monthly.csv · month-by-approach detail and six-month approach totals",
        "Coverage is the share of observed inlet events classified as left, straight or right, including observations from incomplete windows.",
    )
    grid = fig.add_gridspec(2, 2, left=0.105, right=0.948, top=0.79, bottom=0.152, wspace=0.18, hspace=0.45)
    fig.text(0.046, 0.48, "Turn classification coverage (%)", rotation=90, ha="center", va="center", color=MUTED)
    monthly = coverage.loc[coverage.month_utc.ne("all")]
    for arm, area in zip(APPROACHES, grid):
        ax = fig.add_subplot(area)
        rows = monthly.loc[monthly.approach.eq(arm)].sort_values("month_utc")
        x = np.arange(len(rows))
        gain = totals.at[arm, "coverage_gain_pp"]
        ax.plot(x, rows.coverage_after_pct, color="#18766e", marker="o", lw=2.3, label="After repair")
        ax.plot(x, rows.coverage_before_pct, color="#414d64", marker="o", fillstyle="none",
                ms=5.5, linestyle="--", lw=1.5, label="Before repair")
        ax.set_title(f"{arm.title()} · {gain:+.2f} pp across six months", loc="left", pad=8)
        ax.set_xticks(x, month_names(pd.Index(rows.month_utc)))
        ax.set(ylim=(70, 100), yticks=range(70, 101, 10))
        ax.grid(axis="y")
    fig.legend(handles=fig.axes[0].get_lines()[::-1], loc="upper left", bbox_to_anchor=(0.076, 0.873), ncols=2)
    return fig


def plot_repairs(repairs):
    total = repairs.approved_repairs.sum()
    fig = figure(
        "Approved turn repairs",
        f"SIT-PET · Jan–Jun 2025  |  {total:,} previously unresolved inlet events received a turn label.",
        (13, 6.5),
        "Source: repairs_monthly.csv · approved records grouped by UTC month, inlet, repair rule and restored turn",
        "All approved repairs were at the North and West approaches. The same vehicles are counted in both panels.",
    )
    grid = fig.add_gridspec(1, 2, left=0.15, right=0.953, top=0.74, bottom=0.17,
                           width_ratios=(1.12, 1), wspace=0.27)
    left, right = (fig.add_subplot(cell) for cell in grid)
    by_turn = repairs.pivot_table(index=["entry_arm", "turn"], columns="repair_method",
                                  values="approved_repairs", aggfunc="sum", fill_value=0)
    by_turn = by_turn.reindex(columns=METHODS, fill_value=0)
    order = pd.MultiIndex.from_product([APPROACHES, TURNS])
    by_turn = by_turn.reindex(order).dropna(how="all")
    base = np.zeros(len(by_turn))
    for method, color in zip(METHODS, METHOD_COLORS):
        values = by_turn[method].to_numpy()
        left.barh(np.arange(len(by_turn)), values, left=base, height=0.58, color=color, label=METHODS[method])
        base += values
    for row, count in enumerate(base):
        left.text(count + 1600, row, f"{count:,.0f}", va="center", fontsize=9)
    left.set_yticks(np.arange(len(by_turn)), [f"{arm.title()} · {turn}" for arm, turn in by_turn.index])
    left.set(title="Restored movements by rule", xlabel="Approved repairs", xlim=(0, base.max() * 1.19))
    left.invert_yaxis()
    left.grid(axis="x")
    left.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.legend(handles=left.containers, loc="upper left", bbox_to_anchor=(0.08, 0.856), ncols=3, fontsize=9)

    monthly = repairs.groupby(["month_utc", "entry_arm"]).approved_repairs.sum().unstack(fill_value=0)
    x = np.arange(len(monthly))
    for arm, color in zip(("north", "west"), ("#315995", "#bc5f29")):
        right.plot(x, monthly[arm], marker="o", color=color, linewidth=2.2, label=arm.title())
    right.set(title="Monthly repair counts by approach", ylabel="Approved repairs", ylim=(0, None))
    right.set_xticks(x, month_names(monthly.index))
    right.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    right.grid(axis="y")
    right.legend(loc="lower right", ncols=2)
    return fig


def save(fig, output, name):
    path = output / name
    fig.savefig(path, dpi=150, facecolor=PAPER)
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE, help="Directory with the four EDA CSV files.")
    parser.add_argument("--output", type=Path, default=HERE / "figures", help="Directory for the five PNG figures.")
    args = parser.parse_args()

    traffic = pd.read_csv(args.data / "traffic_by_approach_15min.csv")
    availability = pd.read_csv(args.data / "window_availability_monthly.csv")
    coverage = pd.read_csv(args.data / "coverage_monthly.csv")
    repairs = pd.read_csv(args.data / "repairs_monthly.csv")
    windows = window_table(traffic)
    validate_tables(traffic, windows, availability, coverage, repairs)
    print(f"Validated {len(traffic):,} approach rows, {len(windows):,} UTC windows, "
          f"and {repairs.approved_repairs.sum():,} approved repairs.")
    args.output.mkdir(parents=True, exist_ok=True)

    valid = traffic.loc[traffic.vehicle_coverage_ok].merge(
        windows[["entry_bin_utc", "day_type", "local_slot"]], on="entry_bin_utc", validate="many_to_one",
    )
    save(plot_availability(windows, availability), args.output, "01_window_availability.png")
    save(plot_turns(valid), args.output, "02_turning_movements.png")
    save(plot_profiles(valid, windows), args.output, "03_daily_profiles.png")
    save(plot_coverage(coverage), args.output, "04_classification_coverage.png")
    save(plot_repairs(repairs), args.output, "05_approved_repairs.png")


if __name__ == "__main__":
    main()
