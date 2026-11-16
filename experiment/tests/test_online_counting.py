"""Temporal properties of the experimental online counter, independent of raw files."""

import unittest
import numpy as np
import pandas as pd

from experiment.online_counting import extract_track_events, visible_events, count_index, count_asof


class OnlineCountingTests(unittest.TestCase):
    def setUp(self):
        self.config = {"tracking_status": "TRACKING", "vehicle_class": "vehicle",
                       "confirmation_vehicle_points": 3, "maximum_confirmation_gap_ms": 500,
                       "assumed_processing_latency_ms": 200}
        self.polygons = {arm: np.array([[i * 10, 0], [i * 10 + 2, 0], [i * 10 + 2, 2], [i * 10, 2]])
                         for i, arm in enumerate(("north", "east", "south", "west"))}

    def points(self, times, classes=None, x=None, statuses=None):
        return pd.DataFrame({"object_id": 7, "timestamp_ms": times,
                             "object_class": classes or ["vehicle"] * len(times),
                             "tracking_status": statuses or ["TRACKING"] * len(times),
                             "lon_deg": x or [1.0] * len(times), "lat_deg": 1.0})

    def test_confirmation_after_origin_never_backfills_old_snapshot(self):
        points = self.points([899900, 900000, 900100, 900200])
        events = extract_track_events(points, self.polygons, self.config)
        self.assertEqual(int(events.event_time_ms.iloc[0]), 899900)
        self.assertEqual(int(events.available_at_ms.iloc[0]), 900300)
        self.assertTrue(visible_events(events, 900000).empty)
        self.assertEqual(count_asof(count_index(events), 0, "north", 900000), 0)
        self.assertEqual(count_asof(count_index(events), 0, "north", 900300), 1)
        self.assertEqual(count_asof(count_index(events), 900000, "north", 901000), 0)

    def test_future_class_changes_cannot_rewrite_confirmed_event(self):
        early = self.points([1000, 1100, 1200])
        full = self.points(list(range(1000, 2200, 100)), ["vehicle"] * 3 + ["pedestrian"] * 9)
        left = visible_events(extract_track_events(early, self.polygons, self.config), 1400)
        right = visible_events(extract_track_events(full, self.polygons, self.config), 1400)
        pd.testing.assert_frame_equal(left, right)
        self.assertFalse(bool(extract_track_events(full, self.polygons, self.config).reference_vehicle.iloc[0]))

    def test_every_prefix_matches_full_replay_asof(self):
        points = self.points([1000, 1100, 1200, 1300, 1400, 1500], x=[-1, -1, 1, 1, 1, 1])
        full = extract_track_events(points, self.polygons, self.config)
        for origin in (1050, 1150, 1200, 1300, 1399, 1400, 1600):
            prefix = points.loc[points.timestamp_ms.le(origin)]
            expected = extract_track_events(prefix, self.polygons, self.config)
            pd.testing.assert_frame_equal(visible_events(full, origin), visible_events(expected, origin), check_dtype=False)

    def test_gap_and_bad_observations_reset_confirmation(self):
        for points in (
            self.points([1000, 1100, 2000]),
            self.points([1000, 1100, 1200], ["vehicle", "pedestrian", "vehicle"]),
            self.points([1000, 1100, 1200], statuses=["TRACKING", "DRIFTING", "TRACKING"]),
        ):
            self.assertEqual(int(extract_track_events(points, self.polygons, self.config).confirmed_at_ms.iloc[0]), -1)

    def test_first_entry_dedup_does_not_use_future_exit(self):
        points = self.points([1000, 1100, 1200, 1300, 1400], x=[1, 1, 1, 11, 1])
        events = extract_track_events(points, self.polygons, self.config)
        self.assertEqual(len(events), 1)
        self.assertEqual(events.arm.iloc[0], "north")
        self.assertEqual(len(visible_events(events, 2000)), 1)


if __name__ == "__main__":
    unittest.main()
