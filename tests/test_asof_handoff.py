"""Shared-data handoff, strict interfaces and origin-time coverage properties."""
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from experiment.online_counting import extract_track_events
from traffic_preprocessing.asof.common import COUNTS, ROOT, read_json
from traffic_preprocessing.asof.history import CoverageIndex
from traffic_preprocessing.asof.handoff import DATA, load_verified_handoff, read_frame, recover_raw_inputs, verify_training_package
from traffic_preprocessing.asof_pipeline import (fit_main_processor, frozen_solution, load_grid,
                                                query_history_asof, transform_main)


class OriginTimeCoverageTests(unittest.TestCase):
    def setUp(self):
        self.zones = {arm: np.array([[i*10, 0], [i*10+2, 0], [i*10+2, 2], [i*10, 2]])
                      for i, arm in enumerate(("north", "east", "south", "west"))}
        self.config = {"confirmation_vehicle_points": 3, "maximum_confirmation_gap_ms": 500,
                       "tracking_status": "TRACKING", "vehicle_class": "vehicle", "assumed_processing_latency_ms": 200}

    def events(self, times, classes=None):
        frame = pd.DataFrame({"object_id": 7, "timestamp_ms": times, "object_class": classes or ["vehicle"]*len(times),
                              "tracking_status": "TRACKING", "lon_deg": 1., "lat_deg": 1.})
        return extract_track_events(frame, self.zones, self.config)

    def test_late_confirmation_does_not_backfill_or_move_bucket(self):
        e = self.events([899900, 900000, 900100])
        origins = pd.to_datetime([900000, 1800000], unit="ms", utc=True)
        counts, audit = query_history_asof(e, np.arange(-3600100, 1800001, 100), origins)
        self.assertEqual(counts.iloc[0].past_15m_north_confirmed, 0)
        self.assertEqual(counts.iloc[1].past_30m_north_confirmed, 1)
        self.assertEqual(counts.iloc[1].past_15m_north_confirmed, 0)
        self.assertTrue(audit.history_proxy_eligible_at_t.all())

    def test_future_observations_cannot_repair_past_coverage(self):
        seen = np.arange(-100, 898001, 100)
        full = np.r_[seen, np.arange(899900, 1800000, 100)]
        left = CoverageIndex(seen).query(0, 900000, 900000)
        self.assertEqual(left, CoverageIndex(full).query(0, 900000, 900000))
        self.assertFalse(left[0])

    def test_randomized_prefix_invariance(self):
        rng = np.random.default_rng(201)
        for _ in range(40):
            cycles = np.cumsum(rng.integers(50, 1500, size=1000))-2000
            origin = int(cycles[700])
            prefix = cycles[cycles+200 <= origin]
            self.assertEqual(CoverageIndex(cycles).query(origin-200000, origin-1000, origin),
                             CoverageIndex(prefix).query(origin-200000, origin-1000, origin))

    def test_missing_and_stale_observations_are_not_zero(self):
        origins = pd.to_datetime([900000], unit="ms", utc=True)
        events = self.events([1000])
        missing, audit = query_history_asof(events, np.array([], dtype="int64"), origins)
        self.assertTrue(missing.isna().all().all())
        self.assertFalse(audit.iloc[0].history_proxy_eligible_at_t)
        zero, audit = query_history_asof(events, np.arange(-3600100, 900000, 100), origins)
        self.assertTrue(zero.eq(0).all().all())
        self.assertTrue(audit.iloc[0].history_proxy_eligible_at_t)

    def test_internal_gap_missing_head_and_threshold(self):
        c = np.arange(-100, 1800001, 100)
        self.assertFalse(CoverageIndex(c[(c<200000)|(c>202000)]).query(0, 900000, 900000)[0])
        self.assertFalse(CoverageIndex(c[c>0]).query(0, 900000, 900000)[0])
        exact = np.r_[np.arange(-100, 200100, 100), np.arange(201000, 900000, 100)]
        self.assertTrue(CoverageIndex(exact).query(0, 900000, 900000)[0])

    def test_reference_and_future_target_fields_never_change_history(self):
        a = self.events([1000, 1100, 1200])
        b = self.events(list(range(1000, 3000, 100)), ["vehicle"]*3+["pedestrian"]*17)
        b["future_target"] = 999999
        origins = pd.to_datetime([900000], unit="ms", utc=True)
        cycles = np.arange(-3600100, 900000, 100)
        x, audit_x = query_history_asof(a, cycles, origins)
        y, audit_y = query_history_asof(b, cycles, origins)
        pd.testing.assert_frame_equal(x, y)
        pd.testing.assert_frame_equal(audit_x, audit_y)

    def test_invalid_availability_cycles_and_origin_rejected(self):
        e = self.events([1000, 1100, 1200])
        origins = pd.to_datetime([900000], unit="ms", utc=True)
        bad = e.copy(); bad["available_at_ms"] = -1
        with self.assertRaises(ValueError):query_history_asof(bad, [], origins)
        with self.assertRaises(ValueError):query_history_asof(e, [1.5, 2.5], origins)
        with self.assertRaises(ValueError):query_history_asof(e, [], origins+pd.Timedelta(microseconds=1))
        with self.assertRaises(ValueError):query_history_asof(e, CoverageIndex([], latency_ms=0), origins)
        unknown_id = e.copy(); unknown_id["object_id"] = np.nan
        with self.assertRaises(ValueError):query_history_asof(unknown_id, [], origins)


class SharedTrainingHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = load_grid(frozen_solution())
        cls.schema = read_json(DATA / "feature_schema.json")
        cls.train = recover_raw_inputs(read_frame(DATA / "X_train_unscaled.csv.gz"), cls.grid)
        cls.validation = recover_raw_inputs(read_frame(DATA / "X_validation_unscaled.csv.gz"), cls.grid)
        cls.bundle = fit_main_processor(cls.train)

    def test_reconstructed_processor_matches_all_published_matrices(self):
        for split in ("train", "validation", "test"):
            raw = recover_raw_inputs(read_frame(DATA / f"X_{split}_unscaled.csv.gz"), self.grid)
            for variant in ("unscaled", "standardized"):
                expected = read_frame(DATA / f"X_{split}_{variant}.csv.gz")
                actual = transform_main(raw, self.bundle, variant == "standardized")
                self.assertEqual(list(actual.columns), self.schema["selected_columns"])
                np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)

    def test_extra_reordered_missing_or_legacy_inputs_rejected(self):
        missing = self.train.head(2).astype(float); missing[COUNTS[0]] = np.nan
        cases = [self.train.head(2).assign(target=1), self.train.head(2).iloc[:, ::-1],
                 self.train.head(2).drop(columns=COUNTS[0]), missing]
        for frame in cases:
            with self.assertRaises(ValueError):transform_main(frame, self.bundle)
        with self.assertRaises(ValueError):transform_main(self.train.head(2), {"raw_columns": ["legacy"]})

    def test_wrong_calendar_naive_duplicate_or_fractional_counts_rejected(self):
        base = self.train.head(2)
        bad_calendar = base.copy(); bad_calendar["local_hour"] += 1
        naive = base.copy(); naive.index = naive.index.tz_localize(None)
        duplicated = pd.concat([base.iloc[:1], base.iloc[:1]])
        fraction = base.copy(); fraction[COUNTS[0]] += .5
        cases = [bad_calendar, naive, duplicated, fraction]
        for frame in cases:
            with self.assertRaises(ValueError):transform_main(frame, self.bundle)

    def test_holdout_cannot_fit_or_change_training_parameters(self):
        with self.assertRaises(ValueError):fit_main_processor(self.validation)
        before = self.bundle["scaler"].mean_.copy()
        changed = self.validation.copy(); changed[COUNTS] += 100000
        transform_main(changed, self.bundle)
        np.testing.assert_array_equal(before, self.bundle["scaler"].mean_)

    def test_saved_processor_reproduces_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"preprocessor.joblib"; joblib.dump(self.bundle, path)
            pd.testing.assert_frame_equal(transform_main(self.train, self.bundle), transform_main(self.train, joblib.load(path)))

    def test_full_public_handoff_without_raw_download(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/preprocessed") as tmp:
            report = verify_training_package(tmp, audit_local=False)
            self.assertEqual(report["retained_rows"], 10722)
            self.assertEqual(report["split_rows"], {"train": 7031, "validation": 1851, "test": 1840})
            self.assertTrue(report["train_only_scaling_reproduced_all_splits"])
            self.assertFalse(report["actual_live_reception_verified"])
            manifest = read_json(Path(tmp)/"manifest.json")
            self.assertTrue(manifest["complete"] and manifest["verification_passed"])
            loaded_report, saved = load_verified_handoff(tmp)
            self.assertEqual(loaded_report["retained_rows"], report["retained_rows"])
            pd.testing.assert_frame_equal(transform_main(self.validation, saved), transform_main(self.validation, self.bundle))
            (Path(tmp)/"inputs_validation.csv.gz").write_bytes(b"tampered")
            with self.assertRaises(ValueError):load_verified_handoff(tmp)


if __name__ == "__main__":
    unittest.main()
