"""Property and integration checks for time alignment and train-only transforms."""

import copy
import io
import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from traffic_preprocessing.pipeline import (
    ARMS, CALENDAR, KNOWN_STATES, MOVEMENTS, ROOT, TARGETS, WEATHER,
    build_windows, encode_cycles, file_hash, fit_bundle, load_sources,
    split_names, training_selection, transform_inputs,
)


def example_inputs():
    index = pd.date_range("2025-01-01T12:00:00Z", periods=14, freq="1D", name="origin_timestamp_utc")
    local = index.tz_convert("Europe/Vienna")
    return pd.DataFrame({
        "local_hour": local.hour, "local_minute": local.minute, "local_weekday": local.dayofweek,
        "is_weekend": local.dayofweek >= 5, "is_public_holiday": [True] + [False] * 13,
        "tl": np.arange(14, dtype=float), "rf": 40 + np.arange(14, dtype=float),
        "rr": np.arange(14, dtype=float) % 3, "ff": 1 + np.arange(14, dtype=float) / 10,
        "dd": 10 + np.arange(14, dtype=float) * 20, "p": 970 + np.arange(14, dtype=float),
        "past_30m_east_first_touch": 10 + np.arange(14, dtype=float),
    }, index=index)


class UnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "group_a/configs/preprocessing.json").read_text())

    def test_train_statistics_and_holdout_transform_do_not_refit(self):
        train = example_inputs()
        bundle = fit_bundle(train, self.config)
        processor = bundle["transformers"]["standardized"].named_transformers_["numeric"]
        before_mean = processor.named_steps["scaler"].mean_.copy()
        expected = encode_cycles(train)[bundle["continuous_columns"]].mean().to_numpy(float)
        np.testing.assert_allclose(before_mean, expected)
        future = train.iloc[[-1]].copy()
        future["tl"] = 100000
        values = transform_inputs(future, bundle)
        self.assertGreater(values["tl"].iloc[0], 1000)
        np.testing.assert_array_equal(processor.named_steps["scaler"].mean_, before_mean)

    def test_missing_weather_uses_train_median(self):
        train = example_inputs()
        bundle = fit_bundle(train, self.config)
        missing, explicit = train.iloc[[0]].copy(), train.iloc[[0]].copy()
        missing["tl"] = np.nan
        explicit["tl"] = train.tl.median()
        pd.testing.assert_frame_equal(transform_inputs(missing, bundle), transform_inputs(explicit, bundle))

    def test_labels_are_never_consumed_as_features(self):
        train = example_inputs()
        bundle = fit_bundle(train, self.config)
        with_targets = train.assign(**{name: 999999 for name in TARGETS})
        pd.testing.assert_frame_equal(transform_inputs(train, bundle), transform_inputs(with_targets, bundle))
        self.assertFalse(set(TARGETS) & set(bundle["selected_columns"]))

    def test_required_historical_counts_are_not_imputed(self):
        train = example_inputs()
        bundle = fit_bundle(train, self.config)
        for invalid in (np.nan, -1, 1.5):
            bad = train.iloc[[0]].copy()
            bad["past_30m_east_first_touch"] = invalid
            with self.assertRaises(ValueError):
                transform_inputs(bad, bundle)

    def test_infinity_and_wrong_calendar_are_rejected(self):
        train = example_inputs()
        bundle = fit_bundle(train, self.config)
        bad = train.iloc[[0]].copy()
        bad["tl"] = np.inf
        with self.assertRaises(ValueError):
            transform_inputs(bad, bundle)
        bad = train.iloc[[0]].copy()
        bad["local_hour"] = 0
        with self.assertRaises(ValueError):
            transform_inputs(bad, bundle)

    def test_circular_wind_and_calm_encoding(self):
        rows = example_inputs().iloc[:2].copy()
        rows["dd"] = [0, 360]
        encoded = encode_cycles(rows)
        np.testing.assert_allclose(encoded.wind_direction_sin, 0, atol=1e-14)
        np.testing.assert_allclose(encoded.wind_direction_cos, 1, atol=1e-14)
        rows["ff"] = 0
        encoded = encode_cycles(rows)
        self.assertTrue(encoded.wind_direction_sin.eq(0).all())
        self.assertTrue(encoded.wind_direction_cos.eq(0).all())
        self.assertTrue(encoded.wind_is_calm.eq(1).all())

    def test_boundary_warmup_and_target_end(self):
        index = pd.to_datetime(["2025-05-01T01:00Z", "2025-05-01T01:15Z", "2025-05-31T23:45Z", "2025-06-01T00:00Z"])
        names, warm = split_names(index, self.config)
        self.assertEqual(names.tolist(), ["validation", "validation", "validation", "test"])
        self.assertEqual(warm.tolist(), [False, True, True, False])

    def test_training_only_constant_and_duplicate_selection(self):
        columns = pd.DataFrame({"a": [1., 2., 3.], "same_as_a": [1., 2., 3.], "constant": [0., 0., 0.], "b": [3., 1., 2.]})
        kept, dropped = training_selection(columns)
        self.assertEqual(kept, ["a", "b"])
        self.assertEqual(dropped["same_as_a"]["kept_column"], "a")
        self.assertEqual(dropped["constant"]["reason"], "constant_on_train")

    def test_serialized_bundle_reproduces_transform(self):
        train = example_inputs()
        original = fit_bundle(train, self.config)
        buffer = io.BytesIO()
        joblib.dump(original, buffer)
        buffer.seek(0)
        restored = joblib.load(buffer)
        pd.testing.assert_frame_equal(transform_inputs(train, original), transform_inputs(train, restored))

    def test_completion_buffer_excludes_future_track_evidence(self):
        index = pd.date_range("2025-01-01T00:00Z", periods=13, freq="15min", name="origin_timestamp_utc")
        local = index.tz_convert("Europe/Vienna")
        g = pd.DataFrame(index=index)
        for arm in ARMS:
            g[f"{arm}_target_first_touch"] = 1
        g["valid_target"] = g["weather_match"] = True
        g["all_first_touch"] = 4
        g["last_counted_track_end_ms"] = [int(t.timestamp() * 1000) + 900000 + 30000 for t in index]
        g["local_hour"], g["local_weekday"] = local.hour, local.dayofweek
        g["is_weekend"], g["is_public_holiday"] = False, True
        for name in WEATHER:
            g[name] = 1
        lights = pd.DataFrame(index=index)
        lights["signal_complete"] = True
        for movement in MOVEMENTS:
            for state in KNOWN_STATES:
                lights[f"{movement}_{state}_s"] = 900 if state == "red" else 0
        people = pd.DataFrame({f"{arm}_pedestrian_crosswalk_entries": 1 for arm in ARMS}, index=index)
        people["pedestrian_coverage_complete"] = True
        tables = {"traffic": g, "signals": lights, "pedestrians": people}
        buffered, audit, _ = build_windows(tables, self.config)
        self.assertEqual(len(buffered), 8)
        self.assertTrue(audit.loc[buffered.index, "counted_tracks_completed"].all())
        no_delay = copy.deepcopy(self.config)
        no_delay["observation_buffer_minutes"] = 0
        unsafe, _, _ = build_windows(tables, no_delay)
        self.assertEqual(len(unsafe), 0)


class RealDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "group_a/configs/preprocessing.json").read_text())
        cls.tables, _ = load_sources(ROOT / cls.config["source_directory"])
        cls.windows, cls.audit, _ = build_windows(cls.tables, cls.config)
        cls.inputs = cls.windows.drop(columns=TARGETS)
        train_index = cls.audit.index[cls.audit.retained & cls.audit.split.eq("train")]
        cls.train = cls.inputs.loc[train_index]
        cls.bundle = fit_bundle(cls.train, cls.config)

    def test_labels_unchanged_and_no_missing_target(self):
        expected = self.tables["traffic"].loc[self.windows.index, TARGETS].astype("int64")
        pd.testing.assert_frame_equal(self.windows[TARGETS], expected)
        self.assertFalse(self.windows[TARGETS].isna().any().any())

    def test_history_is_buffered_and_completed(self):
        g = self.tables["traffic"]
        ms = np.array([int(t.timestamp() * 1000) for t in self.windows.index])
        for lag in (75, 60, 45, 30):
            historical = g.reindex(self.windows.index - pd.Timedelta(minutes=lag))
            for arm in ARMS:
                np.testing.assert_array_equal(self.inputs[f"past_{lag}m_{arm}_first_touch"], historical[f"{arm}_target_first_touch"])
            self.assertTrue((historical.last_counted_track_end_ms.to_numpy() <= ms).all())
        self.assertFalse(any(c.startswith("past_15m_") for c in self.inputs.columns))

    def test_scaling_mean_and_variance_on_train(self):
        scaled = transform_inputs(self.train, self.bundle)
        numeric = [c for c in self.bundle["continuous_columns"] if c in scaled]
        np.testing.assert_allclose(scaled[numeric].mean(), 0, atol=1e-11)
        np.testing.assert_allclose(scaled[numeric].std(ddof=0), 1, atol=1e-11)
        self.assertTrue(np.isfinite(scaled.to_numpy()).all())
        self.assertEqual(self.bundle["fit_rows"], len(self.train))

    def test_generated_artifacts_match_and_align(self):
        directory = ROOT / self.config["output_directory"]
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for name, entry in manifest["files"].items():
            path = directory / name
            self.assertEqual(path.stat().st_size, entry["bytes"])
            self.assertEqual(file_hash(path), entry["sha256"])
        saved = joblib.load(directory / "preprocessor.joblib")
        for name in ("train", "validation", "test"):
            inputs = pd.read_csv(directory / f"inputs_{name}.csv.gz", index_col=0, parse_dates=True)
            targets = pd.read_csv(directory / f"y_{name}.csv.gz", index_col=0, parse_dates=True)
            self.assertTrue(inputs.index.equals(targets.index))
            for variant in ("unscaled", "standardized"):
                x = pd.read_csv(directory / f"X_{name}_{variant}.csv.gz", index_col=0, parse_dates=True)
                replay = transform_inputs(inputs, saved, variant)
                self.assertTrue(x.index.equals(targets.index))
                self.assertEqual(x.columns.tolist(), replay.columns.tolist())
                np.testing.assert_allclose(x.to_numpy(), replay.to_numpy(), atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
