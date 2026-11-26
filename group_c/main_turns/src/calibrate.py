"""Reconcile train labels and select routing strata by expanding-month validation."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd


ARMS = ["north", "east", "south", "west"]
MOVES = ["left", "straight", "right"]
HOLIDAYS = {"2025-01-01", "2025-01-06", "2025-04-20", "2025-04-21", "2025-05-01"}
GROUPS = {
    "pooled": [],
    "day_type": ["day_type"],
    "peak_clock": ["peak_clock"],
    "both": ["day_type", "peak_clock"],
}
MATERIAL_PP = 0.50


def calendar(index, slots):
    idx = pd.DatetimeIndex(index)
    local = idx.tz_convert("Europe/Vienna")
    holiday = local.strftime("%Y-%m-%d").isin(HOLIDAYS)
    kind = np.where(
        local.weekday >= 5, "weekend", np.where(holiday, "weekday_holiday", "weekday")
    )
    return pd.DataFrame(
        {
            "day_type": np.where(kind == "weekday", "workday", "restday"),
            "calendar_detail": kind,
            "peak_clock": np.where(
                local.strftime("%H:%M").isin(slots), "peak", "offpeak"
            ),
        },
        index=idx,
    )


def peak_slots(targets, days):
    slots = (
        targets.sum(axis=1)
        .groupby(targets.index.tz_convert("Europe/Vienna").strftime("%H:%M"))
        .agg(["mean", "size"])
    )
    eligible = slots.loc[slots["size"] >= max(5, int(np.ceil(days * 30 / 120)))]
    return sorted(
        eligible.sort_values("mean", ascending=False)
        .head(int(np.ceil(len(eligible) * 0.2)))
        .index
    )


def fit(frame, group):
    dims = GROUPS[group]
    counts = (
        frame.groupby(dims)[MOVES].sum() if dims else frame[MOVES].sum().to_frame().T
    )
    if not dims:
        counts.index = ["all"]
    rates = {}
    for idx, row in counts.iterrows():
        key = "|".join(idx) if isinstance(idx, tuple) else str(idx)
        if row.sum() > 0:
            rates[key] = (row / row.sum()).to_dict()
    return rates


def select_model(scores):
    by = scores.pivot(index="month", columns="candidate", values="tv_error_pp")

    def improves(candidate, reference):
        gain = by[reference] - by[candidate]
        return bool((gain > 0).sum() >= 2 and gain.mean() >= MATERIAL_PP)

    simpler = [m for m in ["day_type", "peak_clock"] if improves(m, "pooled")]
    current = min(simpler, key=lambda m: by[m].mean()) if simpler else "pooled"
    return "both" if improves("both", current) else current


def build_cells(repo, cache, out):
    targets = pd.read_csv(
        repo / "data/training/sitpet_asof_v1/y_train.csv.gz",
        index_col=0,
        parse_dates=True,
    )
    expected_days = pd.date_range("2025-01-01", "2025-04-30").strftime("%Y-%m-%d")
    stats = []
    parts = []
    slips = []
    idsets = []
    all_observed = []
    with (
        gzip.open(
            out / "training_entry_ledger.csv.gz", "wt", encoding="utf8", newline=""
        ) as ledger,
        gzip.open(
            out / "unmatched_outlets.csv.gz", "wt", encoding="utf8", newline=""
        ) as unmatched,
    ):
        for d in expected_days:
            stats.append(json.loads((cache / f"{d}.json").read_text()))
            e = pd.read_csv(cache / f"{d}.csv.gz", dtype={"first_out_ms": "Int64"})
            all_observed.append(e.groupby(["in_arm", "classification"]).size())
            e["origin_utc"] = pd.to_datetime(
                e.first_in_ms, unit="ms", utc=True
            ).dt.floor("15min")
            e = e.loc[e.origin_utc.isin(targets.index)].copy()
            ids = e.object_id.to_numpy()
            idsets.append(ids)
            e.insert(0, "source_date_utc", d)
            e.to_csv(ledger, header=len(stats) == 1, index=False)
            e.loc[
                e.classification == "no_continuous_outlet",
                [
                    "source_date_utc",
                    "origin_utc",
                    "object_id",
                    "first_in_ms",
                    "in_arm",
                    "also_seen_on_slip",
                ],
            ].to_csv(unmatched, header=len(stats) == 1, index=False)
            parts.append(e.groupby(["origin_utc", "in_arm", "classification"]).size())
            s = pd.read_csv(cache / f"{d}_slip.csv", dtype={"first_in_ms": "Int64"})
            if len(s):
                s.insert(0, "source_date_utc", d)
                s = s.merge(
                    e[["object_id", "origin_utc", "in_arm", "classification"]],
                    on="object_id",
                    how="left",
                    validate="many_to_one",
                )
                relation = pd.Series("no_retained_first_inlet", index=s.index)
                retained = s.origin_utc.notna()
                relation.loc[retained & (s.first_in_ms < s.start_ms)] = (
                    "segment_after_first_inlet"
                )
                relation.loc[retained & (s.first_in_ms > s.end_ms)] = (
                    "segment_before_first_inlet"
                )
                relation.loc[retained & s.first_in_ms.between(s.start_ms, s.end_ms)] = (
                    "first_inlet_on_segment"
                )
                s["relation_to_retained_first_inlet"] = relation
                slips.append(s)
    ids = np.concatenate(idsets)
    if len(np.unique(ids)) != len(ids):
        raise ValueError(
            "Overlapping raw tracking IDs in retained train entries; reconcile partitions"
        )
    pd.DataFrame(stats).to_csv(out / "source_days.csv", index=False)
    if slips:
        pd.concat(slips, ignore_index=True).to_csv(
            out / "slip_passages.csv.gz", index=False
        )
    counts = pd.concat(parts).groupby(level=[0, 1, 2]).sum().unstack(fill_value=0)
    ix = pd.MultiIndex.from_product(
        [targets.index, ARMS], names=["origin_utc", "in_arm"]
    )
    counts = counts.reindex(ix, fill_value=0)
    full = pd.concat(all_observed).groupby(level=[0, 1]).sum().unstack(fill_value=0)
    kept = counts.groupby(level="in_arm").sum()
    populations = []
    for population, frame in [
        ("all_observed_track_entries", full),
        ("retained_training_windows", kept),
    ]:
        view = pd.DataFrame(
            {"entries": frame.sum(axis=1), "matched": frame[MOVES].sum(axis=1)}
        )
        view["coverage_pct"] = 100 * view.matched / view.entries
        for m in MOVES:
            view[m + "_pct"] = 100 * frame[m] / view.matched
        view["population"] = population
        populations.append(view.reset_index())
    pd.concat(populations, ignore_index=True).to_csv(
        out / "all_observed_vs_retained.csv", index=False
    )
    counts.sum().rename_axis("classification").reset_index(
        name="retained_B_entries"
    ).to_csv(out / "classification_totals.csv", index=False)
    actual = targets.rename(columns={a + "_target_first_touch": a for a in ARMS})
    expected = actual[ARMS].to_numpy().ravel()
    np.testing.assert_array_equal(counts.sum(axis=1), expected)
    for c in [*MOVES, "entry_on_confirmed_slip", "u_turn", "no_continuous_outlet"]:
        if c not in counts:
            counts[c] = 0
    counts["B_entries"] = expected
    counts["matched"] = counts[MOVES].sum(axis=1)
    counts["unresolved"] = (
        counts.B_entries
        - counts.matched
        - counts.entry_on_confirmed_slip
        - counts.u_turn
    )
    cells = counts.reset_index()
    cells.to_csv(out / "window_counts.csv.gz", index=False)
    return cells, targets


def augment(cells, slots):
    frame = cells.copy()
    for col, series in calendar(frame.origin_utc, slots).items():
        frame[col] = series.to_numpy()
    return frame


def calibrate(repo, cache, out):
    out.mkdir(parents=True, exist_ok=True)
    cells, targets = build_cells(repo, cache, out)
    folds = []
    choice = {}
    for month in [2, 3, 4]:
        previous = targets.loc[targets.index.month < month]
        days = (pd.Timestamp(2025, month, 1) - pd.Timestamp(2025, 1, 1)).days
        slots = peak_slots(previous, days)
        by = augment(cells, slots)
        for arm in ARMS:
            train = by.loc[(by.in_arm == arm) & (by.origin_utc.dt.month < month)]
            hold = by.loc[
                (by.in_arm == arm)
                & (by.origin_utc.dt.month == month)
                & (by.matched > 0)
            ].copy()
            for model in GROUPS:
                rates = fit(train, model)
                fallback = fit(train, "pooled")["all"]
                error = 0
                for row in hold.itertuples(index=False):
                    key = (
                        "|".join(getattr(row, d) for d in GROUPS[model])
                        if GROUPS[model]
                        else "all"
                    )
                    p = rates.get(key, fallback)
                    error += (
                        sum(abs(getattr(row, m) - row.matched * p[m]) for m in MOVES)
                        / 2
                    )
                folds.append(
                    dict(
                        in_arm=arm,
                        month=month,
                        candidate=model,
                        matched=int(hold.matched.sum()),
                        tv_error_pp=100 * error / hold.matched.sum(),
                    )
                )
    folds = pd.DataFrame(folds)
    folds.to_csv(out / "strata_month_validation.csv", index=False)
    final_slots = peak_slots(targets, 120)
    frame = augment(cells, final_slots)
    high = targets.sum(axis=1)
    threshold = float(high.quantile(0.8))
    frame["observed_volume"] = np.where(
        frame.origin_utc.map(high) >= threshold, "high_volume", "other"
    )
    summaries = []
    cols = [
        "B_entries",
        "matched",
        *MOVES,
        "entry_on_confirmed_slip",
        "u_turn",
        "unresolved",
        "no_continuous_outlet",
    ]
    for dims in [
        [],
        ["day_type"],
        ["calendar_detail"],
        ["peak_clock"],
        ["day_type", "peak_clock"],
        ["observed_volume"],
    ]:
        levels = frame.groupby(["in_arm", *dims])[cols].sum().reset_index()
        levels["stratification"] = "+".join(dims) or "pooled"
        levels["coverage_pct"] = 100 * levels.matched / levels.B_entries
        for reason in (
            "entry_on_confirmed_slip",
            "no_continuous_outlet",
            "unresolved",
            "u_turn",
        ):
            levels[reason + "_pct_of_entries"] = 100 * levels[reason] / levels.B_entries
        for move in MOVES:
            levels[move + "_pct"] = 100 * levels[move] / levels.matched
        summaries.append(levels)
    pd.concat(summaries, ignore_index=True).to_csv(out / "turn_shares.csv", index=False)
    for arm in ARMS:
        model = select_model(folds[folds.in_arm == arm])
        part = frame.loc[frame.in_arm == arm]
        choice[arm] = dict(
            model=model, rates=fit(part, model), pooled=fit(part, "pooled")["all"]
        )
    config = dict(
        dates=["2025-01-01", "2025-04-30"],
        timezone="Europe/Vienna",
        restday="Saturday, Sunday or public holiday",
        holidays=sorted(HOLIDAYS),
        peak_slots=final_slots,
        observed_high_volume_threshold=threshold,
        selection_margin_pp=MATERIAL_PP,
        origins=len(targets),
        reconciled_cells=len(cells),
        B_entries=int(frame.B_entries.sum()),
        matched=int(frame.matched.sum()),
        arms=choice,
    )
    (out / "routing_policy.json").write_text(json.dumps(config, indent=2))
    print(
        "Full calibration",
        config["B_entries"],
        config["matched"],
        {a: v["model"] for a, v in choice.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["repo", "cache", "out"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    calibrate(args.repo, args.cache, args.out)
