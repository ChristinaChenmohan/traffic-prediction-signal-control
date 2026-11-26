"""Score the six frozen Group B forecasters on the published June SIT-PET holdout."""
import argparse
import hashlib
import io
import json
import math
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from forecast_metrics import ARMS, ROOT, TARGETS, local_slot, scores


PROTOCOL = Path(__file__).with_name("june_protocol.json")
PRIMARY_SUBSETS = ("overall", "high_volume", "peak_clock")


def locked_bytes(protocol, relative_path):
    data = (ROOT.parent / relative_path).read_bytes()
    # The two committed JSON files use different line endings; Git can convert them on checkout.
    forms = [data]
    if relative_path.endswith(".json"):
        lf = data.replace(b"\r\n", b"\n")
        forms.extend((lf, lf.replace(b"\n", b"\r\n")))
    for form in forms:
        header = f"blob {len(form)}\0".encode("ascii")
        if hashlib.sha1(header + form).hexdigest() == protocol["git_blobs"][relative_path]:
            return data
    raise ValueError(f"Frozen input differs from source commit: {relative_path}")


def read_matrix(protocol, name):
    content = locked_bytes(protocol, f"{protocol['data_package']}/{name}.csv.gz")
    frame = pd.read_csv(io.BytesIO(content), compression="gzip", index_col="origin_timestamp_utc")
    frame.index = pd.to_datetime(frame.index, utc=True)
    if not (frame.index.is_unique and frame.index.is_monotonic_increasing
            and np.isfinite(frame.to_numpy(dtype=float)).all()):
        raise ValueError(f"Invalid time index or nonfinite values in {name}")
    return frame


def predict(protocol, matrices, columns, may):
    raw = matrices["unscaled"]
    if list(raw.columns) != columns or not raw.columns.equals(matrices["standardized"].columns):
        raise ValueError("Unexpected feature columns or column order")
    if not raw.index.equals(matrices["standardized"].index):
        raise ValueError("Input variants do not cover the same origins")
    forecasts = {}
    for name in protocol["models"]:
        path = f"group_b/models/{protocol['model_tag']}/{name}.joblib"
        bundle = joblib.load(io.BytesIO(locked_bytes(protocol, path)))
        variant = may["chosen"][name]["input_variant"]
        method = "transform" if name == "persistence" else "predict"
        if (bundle["columns"] != columns or bundle["targets"] != TARGETS
                or bundle["input_variant"] != variant or bundle["method"] != method
                or bundle["clip_min"] != 0):
            raise ValueError(f"Frozen model interface mismatch: {name}")
        model = bundle["estimator"]
        values = getattr(model, method)(matrices[variant])
        values = np.maximum(np.asarray(values, dtype=float), bundle["clip_min"])
        if values.shape != (len(raw), len(ARMS)) or not np.isfinite(values).all():
            raise ValueError(f"Unexpected forecast shape or nonfinite forecasts: {name}")
        forecasts[name] = values
    return forecasts


def paired_rows(delta, timestamps, calendar, draws, confidence):
    # A window contributes four equally weighted arms to the overall MAE.
    series = {"all": delta.mean(axis=1), **dict(zip(ARMS, delta.T))}
    tail = (1 - confidence) / 2
    for arm, gain in series.items():
        daily = pd.Series(gain).groupby(timestamps.normalize()).agg(["sum", "count"])
        daily = daily.reindex(calendar, fill_value=0)
        sums, counts = daily["sum"].to_numpy(), daily["count"].to_numpy()
        den = counts[draws].sum(axis=1)
        valid = den > 0
        distribution = sums[draws].sum(axis=1)[valid] / den[valid]
        low, high = np.quantile(distribution, [tail, 1-tail])
        yield dict(approach=arm, windows=len(gain), rf_minus_xgb_mae=gain.mean(),
                   ci_low=low, ci_high=high, days_with_data=int((counts > 0).sum()),
                   xgb_better_days=int((sums > 0).sum()), rf_better_days=int((sums < 0).sum()),
                   tied_days=int(((counts > 0) & (sums == 0)).sum()))


def evaluate(protocol, may, labels, forecasts):
    times, actual = labels.index, labels.to_numpy()
    masks = {
        "overall": np.ones(len(times), dtype=bool),
        "high_volume": actual.sum(axis=1) >= may["peak_total_threshold"],
        "peak_clock": np.asarray(local_slot(times).isin(may["peak_clock_slots"])),
        "from_june02": times - pd.Timedelta(hours=1) >= pd.Timestamp(protocol["supplement_history_start"]),
    }
    calendar = pd.date_range(protocol["utc_start"], protocol["utc_end_exclusive"], inclusive="left", freq="D")
    interval = protocol["paired_interval"]
    days = len(calendar)
    length = interval["block_days"]
    rng = np.random.default_rng(interval["seed"])
    starts = rng.integers(days, size=(interval["resamples"], math.ceil(days / length)))
    draws = ((starts[:, :, None] + np.arange(length)) % days).reshape(len(starts), -1)[:, :days]

    metrics, paired = [], []
    for subset, mask in masks.items():
        observed = actual[mask]
        if not len(observed):
            raise ValueError(f"No eligible timestamps in {subset}")
        for name, values in forecasts.items():
            predicted = values[mask]
            slices = [("all", observed, predicted), *zip(ARMS, observed.T, predicted.T)]
            for arm, y, p in slices:
                metrics.append(dict(model=name, subset=subset, approach=arm, windows=len(observed),
                                    **scores(y, p)))
        if subset in PRIMARY_SUBSETS:
            rf = np.abs(forecasts[protocol["reference_model"]][mask] - observed)
            xgb = np.abs(forecasts[protocol["main_model"]][mask] - observed)
            for row in paired_rows(rf - xgb, times[mask], calendar, draws, interval["confidence"]):
                paired.append(dict(subset=subset, **row))
    return pd.DataFrame(metrics), pd.DataFrame(paired)


def plot_errors(metrics, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    names = ["persistence", "linear", "knn", "tree", "rf", "xgb"]
    labels = ["Persistence", "Linear regression", "KNN", "Regression tree", "Random forest", "XGBoost"]
    titles = ["All windows", "High observed volume", "Fixed peak hours"]
    panels = [metrics[metrics.subset.eq(s)].pivot(index="model", columns="approach", values="mae")
              .loc[names, ["all", *ARMS]].to_numpy() for s in PRIMARY_SUBSETS]
    fig = Figure(figsize=(12.5, 4.7), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3, sharey=True)
    lo, hi = float(np.min(panels)), float(np.max(panels))
    for ax, panel, title in zip(axes, panels, titles):
        cell = ax.imshow(panel, vmin=lo, vmax=hi, cmap="Blues", aspect="auto")
        ax.set(xticks=range(5), xticklabels=["All", "E", "W", "S", "N"], title=title,
               yticks=range(6), yticklabels=labels)
        ax.tick_params(length=0)
        for row, col in np.ndindex(panel.shape):
            value = panel[row, col]
            color = "white" if value > lo + .60 * (hi - lo) else "#142639"
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", color=color, fontsize=9,
                    fontweight="bold" if row >= 4 else "normal")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("June 2025 forecast MAE  |  vehicles per approach per 15 min", fontsize=15)
    fig.colorbar(cell, ax=axes, shrink=.86, label="MAE (lower is better)")
    fig.savefig(output, dpi=175)


def run(output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    may = json.loads(locked_bytes(protocol, "group_b/results/forecast_may/manifest.json"))
    schema = json.loads(locked_bytes(protocol, f"{protocol['data_package']}/feature_schema.json"))
    matrices = {v: read_matrix(protocol, f"X_test_{v}") for v in ("unscaled", "standardized")}
    times = matrices["unscaled"].index
    start, end = pd.Timestamp(protocol["utc_start"]), pd.Timestamp(protocol["utc_end_exclusive"])
    if (len(times) != protocol["expected_windows"] or not times.equals(times.floor("15min"))
            or (times - pd.Timedelta(hours=1) < start).any() or (times + pd.Timedelta(minutes=15) > end).any()):
        raise ValueError("Origins disagree with the published June split")

    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        product = Path(temp) / "forecast_june"
        product.mkdir()
        with threadpool_limits(limits=1):
            forecasts = predict(protocol, matrices, schema["selected_columns"], may)
        index = pd.MultiIndex.from_product([times, ARMS], names=["origin_timestamp_utc", "approach"])
        forecast_table = pd.DataFrame({m: arr.ravel() for m, arr in forecasts.items()}, index=index)
        table_path = product / "predictions.csv.gz"
        forecast_table.to_csv(table_path, compression={"method": "gzip", "mtime": 0})
        prediction_hash = hashlib.sha256(table_path.read_bytes()).hexdigest()

        # All six forecasts are fixed on disk before the first access to June labels.
        labels = read_matrix(protocol, "y_test")
        if list(labels.columns) != TARGETS or not labels.index.equals(times):
            raise ValueError("Target directions or timestamps differ from the forecast table")
        if (labels < 0).any().any() or not np.equal(labels.to_numpy() % 1, 0).all():
            raise ValueError("The reference traffic counts must be nonnegative integers")
        metrics, paired = evaluate(protocol, may, labels, forecasts)
        metrics.to_csv(product / "metrics.csv", index=False)
        paired.to_csv(product / "paired_rf_xgb.csv", index=False)
        plot_errors(metrics, product / "june_mae.png")
        manifest = {
            "source_commit": protocol["source_commit"],
            "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
            "prediction_sha256_before_labels": prediction_hash,
            "runtime": {"python": platform.python_version(), **{p: version(p) for p in
                        ("scikit-learn", "xgboost", "numpy", "pandas", "joblib", "matplotlib")}},
            "valid_windows": len(times), "calendar_days_with_windows": times.normalize().nunique(),
            "first_origin_utc": times.min().isoformat(), "last_origin_utc": times.max().isoformat(),
            "approach_order": ARMS, "approach_predictions_per_model": len(index),
            "models": list(forecasts), "peak_total_threshold": may["peak_total_threshold"],
            "peak_clock_slots_vienna": may["peak_clock_slots"],
            "windows_by_subset": metrics.drop_duplicates("subset").set_index("subset").windows.to_dict(),
            "output_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(product.iterdir())},
        }
        (product / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        product.rename(output)
    print(metrics[metrics.approach.eq("all")].pivot(index="model", columns="subset", values="mae").round(5))
    print(paired[paired.approach.eq("all")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "forecast_june")
    run(parser.parse_args().output)
