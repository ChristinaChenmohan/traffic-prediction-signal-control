"""Validate, rebuild time-aligned windows, and fit preprocessing on train only.

No EDA, feature-importance selection, forecasting model, or raw-data download.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import platform
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("east", "west", "south", "north")
TARGETS = [f"{arm}_target_first_touch" for arm in ARMS]
MOVEMENTS = ("east_right", "west_right", "south_left", "south_straight", "north_left", "north_straight")
KNOWN_STATES = ("red", "green", "yellow", "redyellow")
ALL_STATES = (*KNOWN_STATES, "unknown", "missing")
WEATHER = ("tl", "rf", "rr", "ff", "dd", "p")
CALENDAR = ("local_hour", "local_weekday", "is_weekend", "is_public_holiday")
SOURCE_TABLES = {
    "traffic": ("traffic_weather_15min.csv.gz", "origin_timestamp_utc"),
    "signals": ("signal_states_15min.csv.gz", "interval_start_utc"),
    "pedestrians": ("pedestrian_crosswalks_15min.csv.gz", "interval_start_utc"),
    "windows": ("training_windows_with_pedestrians.csv.gz", "origin_timestamp_utc"),
}


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, frame, index=True):
    # Empty gzip filename and fixed mtime make CSV outputs reproducible.
    with Path(path).open("wb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                frame.to_csv(text, index=index, lineterminator="\n")


def read_table(path, time_column):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    require(len(header) == len(set(header)), f"Duplicate column names: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    require(time_column in frame, f"Missing time column: {path}")
    frame[time_column] = pd.to_datetime(frame[time_column], utc=True, errors="raise")
    exact_duplicates = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().set_index(time_column).sort_index()
    require(frame.index.is_unique, f"Conflicting duplicate timestamps: {path}")
    require(not frame.index.hasnans, f"Missing timestamps: {path}")
    frame.index.name = "origin_timestamp_utc"
    return frame, exact_duplicates


def count_values(frame, columns, nullable=False):
    values = frame[columns].to_numpy(dtype=float)
    observed = values[np.isfinite(values)]
    require(not np.isinf(values).any(), f"Infinite count: {columns}")
    require(nullable or not np.isnan(values).any(), f"Missing required count: {columns}")
    require(np.all(observed >= 0) and np.all(observed == np.floor(observed)), f"Negative/fractional count: {columns}")


def bool_column(series, name):
    require(series.notna().all() and series.isin([True, False]).all(), f"Invalid boolean: {name}")
    return series.astype(bool)


def validate_config(config):
    require(config["history_bins"] == 4 and config["bin_minutes"] == 15, "This schema expects four 15-minute history bins")
    buffer = config["observation_buffer_minutes"]
    require(isinstance(buffer, int) and buffer >= 0 and buffer % 15 == 0, "Observation buffer must be a nonnegative multiple of 15")
    require(config["require_counted_tracks_completed"], "Counted-track completion guard must remain enabled")
    require(config["require_complete_signals"] and config["require_complete_pedestrians"], "This profile requires complete signals and pedestrians")
    require(config["split_history_policy"] == "full_history_inside_split", "Unsupported history boundary policy")
    require(config["missing_numeric_strategy"] == "median", "Unsupported imputation policy")
    require(not config["clip_statistical_outliers"], "Statistical clipping is outside this preprocessing profile")
    bounds = []
    require(list(config["splits"]) == ["train", "validation", "test"], "Expected train, validation, test in time order")
    for name, (start, end) in config["splits"].items():
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        require(a.tzinfo is not None and b.tzinfo is not None and a < b, f"Invalid split: {name}")
        bounds.append((a.tz_convert("UTC"), b.tz_convert("UTC")))
    require(all(a[1] == b[0] for a, b in zip(bounds, bounds[1:])), "Split boundaries must be contiguous and non-overlapping")


def load_sources(source):
    manifest = json.loads((source / "dataset_manifest.json").read_text(encoding="utf-8"))
    for name, entry in manifest["files"].items():
        path = source / name
        require(path.stat().st_size == entry["size_bytes"] and file_hash(path) == entry["sha256"], f"Source manifest mismatch: {name}")
    tables, duplicate_counts = {}, {}
    for key, (name, time_column) in SOURCE_TABLES.items():
        tables[key], duplicate_counts[key] = read_table(source / name, time_column)
    g, s, p, w = (tables[k] for k in ("traffic", "signals", "pedestrians", "windows"))
    expected = pd.date_range(manifest["start_utc_inclusive"], manifest["end_utc_exclusive"], freq="15min", inclusive="left", tz="UTC")
    require(g.index.equals(expected), "Traffic grid is not the expected continuous UTC grid")
    require(s.index.equals(g.index) and p.index.equals(g.index), "Source time grids differ")
    count_values(g, [f"{a}_first_touch" for a in ARMS])
    count_values(g, TARGETS, nullable=True)
    valid = bool_column(g.valid_target, "valid_target")
    require(g[TARGETS].notna().all(axis=1).equals(valid), "Target missing masks disagree with coverage")
    for arm in ARMS:
        np.testing.assert_array_equal(g.loc[valid, f"{arm}_first_touch"], g.loc[valid, f"{arm}_target_first_touch"])
    np.testing.assert_array_equal(g[[f"{a}_first_touch" for a in ARMS]].sum(axis=1), g.all_first_touch)
    for movement in MOVEMENTS:
        values = s[[f"{movement}_{state}_s" for state in ALL_STATES]].to_numpy(float)
        require(np.isfinite(values).all() and (values >= 0).all(), f"Invalid signal duration: {movement}")
        np.testing.assert_allclose(values.sum(axis=1), 900, atol=1e-6, rtol=0)
    signal_complete = np.ones(len(s), dtype=bool)
    for movement in MOVEMENTS:
        signal_complete &= np.isclose(s[[f"{movement}_{state}_s" for state in KNOWN_STATES]].sum(axis=1), 900, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(signal_complete, bool_column(s.signal_complete, "signal_complete"))
    ped_columns = [f"{a}_pedestrian_crosswalk_entries" for a in ARMS]
    count_values(p, ped_columns, nullable=True)
    require(p[ped_columns].notna().all(axis=1).equals(bool_column(p.pedestrian_coverage_complete, "pedestrian_coverage_complete")), "Pedestrian missing masks disagree with coverage")
    weather_match = bool_column(g.weather_match, "weather_match")
    for name in ("weather_obs_timestamp_utc", "weather_available_at_utc_assumed"):
        g[name] = pd.to_datetime(g[name], utc=True)
    require((g.loc[weather_match, "weather_available_at_utc_assumed"] <= g.index[weather_match]).all(), "Future weather joined as an input")
    age = (g.index.to_series() - g.weather_obs_timestamp_utc).dt.total_seconds() / 60
    np.testing.assert_allclose(age[weather_match], g.loc[weather_match, "weather_age_minutes"])
    require(age[weather_match].ge(60).all() and age[weather_match].lt(120).all(), "Unexpected weather age")
    for field in WEATHER:
        require(np.isfinite(g.loc[weather_match, field].to_numpy(float)).all(), f"Invalid matched weather: {field}")
    require(g.loc[weather_match, "rf"].between(0, 100).all(), "Humidity outside 0-100 percent")
    require(g.loc[weather_match, "rr"].ge(0).all() and g.loc[weather_match, "ff"].ge(0).all(), "Negative rain or wind")
    require(g.loc[weather_match, "dd"].between(0, 360).all(), "Wind direction outside 0-360 degrees")
    count_values(w, TARGETS)
    np.testing.assert_array_equal(w[TARGETS], g.reindex(w.index)[TARGETS])
    for lag in (60, 45, 30, 15):
        keys = w.index - pd.Timedelta(minutes=lag)
        starts = pd.to_datetime(w[f"past_{lag}m_start_utc"], utc=True)
        require(pd.DatetimeIndex(starts).equals(keys), f"Incorrect original lag timestamps: {lag}")
        for arm in ARMS:
            np.testing.assert_array_equal(w[f"past_{lag}m_{arm}_first_touch"], g.reindex(keys)[f"{arm}_target_first_touch"])
            np.testing.assert_array_equal(w[f"past_{lag}m_{arm}_pedestrian_crosswalk_entries"], p.reindex(keys)[f"{arm}_pedestrian_crosswalk_entries"])
        for movement in MOVEMENTS:
            for state in ALL_STATES:
                column = f"{movement}_{state}_s"
                np.testing.assert_allclose(w[f"past_{lag}m_{column}"], s.reindex(keys)[column], atol=1e-6, rtol=0)
    return tables, {"exact_duplicate_rows_removed": duplicate_counts, "source_manifest_verified": True, "structural_checks_passed": True}


def lag_offsets(config):
    return [config["observation_buffer_minutes"] + 15 * n for n in (4, 3, 2, 1)]


def split_names(index, config):
    names = pd.Series("outside_splits", index=index)
    inside_history = pd.Series(False, index=index)
    oldest = max(lag_offsets(config))
    for name, (start, end) in config["splits"].items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        in_split = (index >= start) & (index + pd.Timedelta(minutes=15) <= end)
        names.loc[in_split] = name
        inside_history.loc[in_split] = index[in_split] - pd.Timedelta(minutes=oldest) >= start
    return names, inside_history


def build_windows(tables, config):
    g, s, p = (tables[k] for k in ("traffic", "signals", "pedestrians"))
    index = g.index
    local = index.tz_convert(config["local_timezone"])
    require(np.array_equal(g.local_hour, local.hour) and np.array_equal(g.local_weekday, local.dayofweek), "Calendar fields disagree with local timezone")
    require(np.array_equal(g.is_weekend, local.dayofweek >= 5), "Weekend fields disagree with local timezone")
    columns = {name: g[name] for name in (*CALENDAR, *WEATHER, *TARGETS)}
    columns["local_minute"] = pd.Series(local.minute, index=index)
    audit = pd.DataFrame(index=index)
    audit["target_observed"] = g.valid_target
    audit["weather_available"] = g.weather_match
    for name in ("history_present", "history_observed", "signals_complete", "pedestrians_complete", "counted_tracks_completed"):
        audit[name] = True
    origins_ms = np.array([int(t.timestamp() * 1000) for t in index], dtype=np.int64)
    for lag in lag_offsets(config):
        keys = index - pd.Timedelta(minutes=lag)
        h, lights, people = (table.reindex(keys).set_axis(index) for table in (g, s, p))
        prefix = f"past_{lag}m_"
        audit.history_present &= keys.isin(g.index)
        audit.history_observed &= h.valid_target.fillna(False).astype(bool)
        audit.signals_complete &= lights.signal_complete.fillna(False).astype(bool)
        audit.pedestrians_complete &= people.pedestrian_coverage_complete.fillna(False).astype(bool)
        # No counted vehicles in an observed bucket needs no completion timestamp.
        completed = h.last_counted_track_end_ms.le(origins_ms) | h.all_first_touch.eq(0)
        audit.counted_tracks_completed &= completed.fillna(False)
        for arm in ARMS:
            columns[prefix + f"{arm}_first_touch"] = h[f"{arm}_target_first_touch"]
            columns[prefix + f"{arm}_pedestrian_crosswalk_entries"] = people[f"{arm}_pedestrian_crosswalk_entries"]
        for movement in MOVEMENTS:
            for state in KNOWN_STATES:
                columns[prefix + f"{movement}_{state}_s"] = lights[f"{movement}_{state}_s"]
    audit["split"], audit["history_inside_split"] = split_names(index, config)
    checks = ["target_observed", "weather_available", "history_present", "history_observed", "signals_complete", "pedestrians_complete", "counted_tracks_completed", "history_inside_split"]
    mask = pd.Series(True, index=index)
    funnel = []
    for column in checks:
        previous = int(mask.sum())
        mask &= audit[column]
        funnel.append({"check": column, "remaining": int(mask.sum()), "removed_at_step": previous - int(mask.sum())})
    audit["retained"] = mask
    audit["was_original_candidate"] = index.isin(tables["windows"].index) if "windows" in tables else False
    audit["exclusion_reasons"] = [";".join(c for c in checks if not row[c]) for row in audit[checks].to_dict("records")]
    selected = pd.DataFrame(columns, index=index).loc[mask].copy()
    count_values(selected, TARGETS)
    selected[TARGETS] = selected[TARGETS].astype("int64")
    return selected, audit, funnel


def encode_cycles(inputs, timezone="Europe/Vienna"):
    """Deterministic encoding; consumes only explicit past inputs and origin time."""
    frame = inputs.copy()
    require(isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None, "Inputs require a timezone-aware DatetimeIndex")
    local = frame.index.tz_convert(timezone)
    require(np.array_equal(frame.local_hour, local.hour), "Input local hour disagrees with origin timestamp")
    require(np.array_equal(frame.local_minute, local.minute), "Input local minute disagrees with origin timestamp")
    require(np.array_equal(frame.local_weekday, local.dayofweek), "Input weekday disagrees with origin timestamp")
    require(np.array_equal(frame.is_weekend, local.dayofweek >= 5), "Input weekend disagrees with origin timestamp")
    clock = 2 * np.pi * (local.hour * 60 + local.minute) / 1440
    frame["time_of_day_sin"], frame["time_of_day_cos"] = np.sin(clock), np.cos(clock)
    angle = np.deg2rad(pd.to_numeric(frame.dd, errors="raise"))
    calm = frame.ff.eq(0)
    frame["wind_direction_sin"] = np.sin(angle).where(~calm, 0)
    frame["wind_direction_cos"] = np.cos(angle).where(~calm, 0)
    frame["wind_is_calm"] = calm.astype("int64")
    frame = frame.drop(columns=["local_hour", "local_minute", "dd"])
    return frame


def training_selection(encoded):
    kept, dropped = [], {}
    for column in encoded.columns:
        values = encoded[column].to_numpy()
        if np.all(values == values[0]):
            dropped[column] = {"reason": "constant_on_train", "value": float(values[0])}
            continue
        duplicate = next((name for name in kept if np.array_equal(values, encoded[name].to_numpy())), None)
        if duplicate is not None:
            dropped[column] = {"reason": "exact_duplicate_on_train", "kept_column": duplicate}
        else:
            kept.append(column)
    return kept, dropped


def fit_bundle(train_inputs, config):
    prepared = encode_cycles(train_inputs, config["local_timezone"])
    require(not np.isinf(prepared.to_numpy(dtype=float)).any(), "Infinite feature before fitting")
    binary = ["is_weekend", "is_public_holiday", "wind_is_calm"]
    categorical = ["local_weekday"]
    continuous = [c for c in prepared if c not in binary + categorical]
    require(prepared[continuous].notna().any(axis=0).all(), "A continuous feature is entirely missing in train")
    transformers = {}
    for variant in ("unscaled", "standardized"):
        steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
        if variant == "standardized":
            steps.append(("scaler", StandardScaler()))
        processor = ColumnTransformer([
            ("numeric", Pipeline(steps), continuous),
            ("binary", "passthrough", binary),
            ("weekday", OneHotEncoder(categories=[list(range(7))], handle_unknown="error", sparse_output=False), categorical),
        ], verbose_feature_names_out=False, remainder="drop")
        processor.fit(prepared)
        transformers[variant] = processor
    names = transformers["unscaled"].get_feature_names_out().tolist()
    require(names == transformers["standardized"].get_feature_names_out().tolist(), "Variant columns disagree")
    encoded = pd.DataFrame(np.asarray(transformers["unscaled"].transform(prepared), dtype=float), index=prepared.index, columns=names)
    kept, dropped = training_selection(encoded)
    if not config["drop_training_constants"] or not config["drop_training_exact_duplicates"]:
        raise ValueError("This version expects training-only constant and exact-duplicate removal enabled")
    return {"schema_version": 1, "transformers": transformers, "raw_columns": train_inputs.columns.tolist(),
            "encoded_columns": names, "selected_columns": kept, "dropped_columns": dropped,
            "continuous_columns": continuous, "local_timezone": config["local_timezone"],
            "history_offsets_minutes": lag_offsets(config), "observation_buffer_minutes": config["observation_buffer_minutes"],
            "target_columns": TARGETS, "fit_rows": len(train_inputs),
            "fit_origin_start": train_inputs.index.min().isoformat(), "fit_origin_end": train_inputs.index.max().isoformat()}


def transform_inputs(inputs, bundle, variant="standardized"):
    """Transform pre-aggregated historical inputs; never fit or read targets.

    inputs must have origin_timestamp_utc as a timezone-aware index, four delayed
    history buckets, source weather, local calendar and local_minute. This API
    does not aggregate new raw trajectories or certify retrospective ped labels.
    """
    require(variant in bundle["transformers"], "Unknown transform variant")
    missing = set(bundle["raw_columns"]) - set(inputs.columns)
    require(not missing, f"Missing input columns: {sorted(missing)}")
    raw = inputs[bundle["raw_columns"]]
    require(not np.isinf(raw.to_numpy(dtype=float)).any(), "Infinite runtime input")
    counts = [c for c in raw if c.endswith("_first_touch") or c.endswith("_pedestrian_crosswalk_entries")]
    count_values(raw, counts)
    for name in ("is_weekend", "is_public_holiday"):
        bool_column(raw[name], name)
    prepared = encode_cycles(raw, bundle["local_timezone"])
    values = np.asarray(bundle["transformers"][variant].transform(prepared), dtype=float)
    frame = pd.DataFrame(values, index=inputs.index, columns=bundle["encoded_columns"])[bundle["selected_columns"]]
    require(np.isfinite(frame.to_numpy()).all(), "Nonfinite transformed features")
    return frame


def load_bundle(path):
    """Load only a trusted locally generated joblib artifact."""
    return joblib.load(path)


def source_dictionary(columns):
    entries = []
    for name in columns:
        if name in TARGETS:
            role, unit = "target", "observed tracks / 15 minutes"
        elif name.startswith("past_") and (name.endswith("_first_touch") or name.endswith("_crosswalk_entries")):
            role, unit = "historical_business_input", "observed tracks / 15 minutes"
        elif name.startswith("past_") and name.endswith("_s"):
            role = "quality_audit" if name.endswith(("_unknown_s", "_missing_s")) else "historical_business_input"
            unit = "seconds / 15 minutes"
        elif name in (*WEATHER, *CALENDAR):
            role, unit = "business_input", {"tl": "degC", "rf": "%", "rr": "mm / observed hour", "ff": "m/s", "dd": "degrees", "p": "hPa"}.get(name, "calendar category")
        elif "timestamp" in name or name.endswith("_start_utc"):
            role, unit = "time_key", "timezone-aware timestamp"
        elif name == "station_id":
            role, unit = "provenance", "station identifier"
        else:
            role, unit = "quality_audit", "flag or observation age"
        entries.append({"column": name, "role": role, "unit": unit, "lag_note": "Original source uses 60/45/30/15; rebuilt buffered profile uses 75/60/45/30 minutes" if name.startswith("past_") else ""})
    return entries


def availability_audit(tables):
    g, w = tables["traffic"], tables["windows"]
    ms = np.array([int(t.timestamp() * 1000) for t in w.index])
    result = {}
    for buffer in (0, 15):
        late = np.zeros(len(w), dtype=bool)
        for n in (4, 3, 2, 1):
            h = g.reindex(w.index - pd.Timedelta(minutes=15*n + buffer))
            late |= h.last_counted_track_end_ms.to_numpy() > ms
        result[f"buffer_{buffer}m_late_counted_track_windows"] = int(late.sum())
    return {"original_candidate_rows": len(w), **result,
            "scope": "Counted-vehicle track-end proxy only; no per-pedestrian completion timestamps. Publication filtering and retrospectively inferred signals remain offline-data limitations."}


def run(config_path, output_override=None):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    source = ROOT / config["source_directory"]
    output = Path(output_override).resolve() if output_override else ROOT / config["output_directory"]
    require(not output.is_relative_to(source), "Output must not overwrite the source dataset")
    tables, checks = load_sources(source)
    selected, audit, funnel = build_windows(tables, config)
    inputs = selected.drop(columns=TARGETS)
    split = audit.loc[selected.index, "split"]
    pieces = {name: inputs.loc[split.eq(name)] for name in config["splits"]}
    require(all(len(part) > 0 for part in pieces.values()), "At least one split is empty")
    bundle = fit_bundle(pieces["train"], config)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cleaned_windows.csv.gz", selected)
    write_csv(output / "sample_audit.csv.gz", audit)
    split_index = pd.DataFrame({"split": split, "history_start_utc": selected.index - pd.Timedelta(minutes=max(lag_offsets(config))),
                                "history_end_exclusive_utc": selected.index - pd.Timedelta(minutes=config["observation_buffer_minutes"]),
                                "target_end_exclusive_utc": selected.index + pd.Timedelta(minutes=15)})
    write_csv(output / "split_index.csv.gz", split_index)
    feature_missing = {}
    for name, part in pieces.items():
        write_csv(output / f"inputs_{name}.csv.gz", part)
        write_csv(output / f"y_{name}.csv.gz", selected.loc[part.index, TARGETS])
        for variant in ("unscaled", "standardized"):
            write_csv(output / f"X_{name}_{variant}.csv.gz", transform_inputs(part, bundle, variant))
        feature_missing[name] = {c: int(v) for c, v in part.isna().sum().items() if v}
    joblib.dump(bundle, output / "preprocessor.joblib", compress=3)
    write_json(output / "config.json", config)
    write_json(output / "source_column_dictionary.json", source_dictionary(["origin_timestamp_utc", *tables["windows"].columns]))
    schema = {key: value for key, value in bundle.items() if key != "transformers"}
    schema["selected_feature_groups"] = {
        "traffic": [c for c in bundle["selected_columns"] if c.endswith("_first_touch")],
        "signals": [c for c in bundle["selected_columns"] if c.endswith("_s")],
        "pedestrians": [c for c in bundle["selected_columns"] if c.endswith("_crosswalk_entries")],
        "weather": [c for c in bundle["selected_columns"] if c in WEATHER or c.startswith("wind_")],
        "calendar": [c for c in bundle["selected_columns"] if c.startswith(("time_of_day_", "local_weekday_")) or c in ("is_weekend", "is_public_holiday")],
    }
    write_json(output / "feature_schema.json", schema)
    numeric_fit = bundle["transformers"]["standardized"].named_transformers_["numeric"]
    write_json(output / "numeric_transform_parameters.json", {
        "fit_split": "train", "fit_rows": bundle["fit_rows"],
        "columns": bundle["continuous_columns"], "imputer_medians": numeric_fit.named_steps["imputer"].statistics_.tolist(),
        "scaler_mean": numeric_fit.named_steps["scaler"].mean_.tolist(), "scaler_scale": numeric_fit.named_steps["scaler"].scale_.tolist(),
        "scaler_variance": numeric_fit.named_steps["scaler"].var_.tolist(),
    })
    report = {**checks, "scope": "Preprocessing existing derived data; no EDA or predictive model training",
              "source_rows": {k: len(v) for k, v in tables.items()}, "sample_funnel": funnel,
              "retained_rows": len(selected), "split_rows": {name: len(part) for name, part in pieces.items()},
              "target_columns": TARGETS, "business_input_columns": len(inputs.columns),
              "encoded_columns_before_selection": len(bundle["encoded_columns"]), "model_feature_columns": len(bundle["selected_columns"]),
              "dropped_columns": bundle["dropped_columns"], "input_missing_by_split": feature_missing,
              "imputation_applied_to_present_dataset": any(feature_missing.values()),
              "statistical_outlier_deletion": False, "target_imputation": False, "target_scaling": False,
              "availability_audit": availability_audit(tables), "observation_buffer_minutes": config["observation_buffer_minutes"],
              "window_origin_comparison": {
                  "shared_with_original": int((audit.retained & audit.was_original_candidate).sum()),
                  "original_only": int((~audit.retained & audit.was_original_candidate).sum()),
                  "buffered_only": int((audit.retained & ~audit.was_original_candidate).sum()),
              },
              "fit_split": "train", "eda_owner": "teammate", "pedestrian_availability": "Retrospective source labels; no per-track completion bound in packaged pedestrian data",
              "source_scope": "Observed region track counts, not complete upstream arrival demand or queue ground truth"}
    write_json(output / "quality_report.json", report)
    sizes = " / ".join(f"{name}: {len(part):,}" for name, part in pieces.items())
    (output / "PREPROCESSING_REPORT.md").write_text(
        "# Preprocessing result\n\n"
        f"Retained {len(selected):,} rows. {sizes}. Selected {len(bundle['selected_columns'])} model features and four unchanged flow targets.\n\n"
        f"Window origin comparison: {report['window_origin_comparison']}. A buffered rebuild changes membership; it is not simply dropping a fixed number of original rows. See sample_audit.csv.gz.\n\n"
        f"Observation buffer: {config['observation_buffer_minutes']} minutes. Four historical bins begin {lag_offsets(config)} minutes before the origin. "
        "At 09:00, the default profile uses 07:45-08:45 and targets 09:00-09:15. This is a buffered variant, not the original immediate-history task.\n\n"
        "Continuous inputs use train-fitted median imputation and StandardScaler; weekday is one-hot, clock/wind are cyclic. "
        "Only training constants and exact duplicate model columns are removed. Targets and real high-flow peaks are preserved.\n\n"
        "The vehicle completion guard uses a partial archived-track bound. Pedestrian labels and publication filtering are retrospective; "
        "this artifact does not certify live detector availability. EDA and predictive model training are outside this run.\n\n"
        "Use inputs_<split>.csv.gz plus preprocessor.joblib for repeatable transforms; X files are already encoded and y files remain vehicle counts. "
        "Do not fit another scaler on validation/test or train on metadata/quality flags.\n", encoding="utf-8")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    manifest = {"schema_version": 1, "git_base_revision": revision, "implementation_sha256": file_hash(Path(__file__)),
                "config_sha256": file_hash(config_path), "input_manifest_sha256": file_hash(source / "dataset_manifest.json"),
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__},
                "files": {p.name: {"bytes": p.stat().st_size, "sha256": file_hash(p)} for p in sorted(output.iterdir()) if p.is_file() and p.name != "manifest.json"}}
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), "split_rows": report["split_rows"], "features": report["model_feature_columns"], "targets": len(TARGETS), "observation_buffer_minutes": config["observation_buffer_minutes"]}, ensure_ascii=True, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "group_a/configs/preprocessing.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.config, args.output)
