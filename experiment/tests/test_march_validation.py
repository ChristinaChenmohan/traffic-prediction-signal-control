import unittest

import numpy as np
import pandas as pd

from experiment.run_march_validation import MISSING, POLYGONS, summarize, visible_counts


def north_samples(timestamps):
    lon, lat = np.mean(POLYGONS["north"], axis=0)
    return pd.DataFrame({
        "object_id": 10, "timestamp_ms": timestamps, "lon_deg": lon, "lat_deg": lat,
        "tracking_status": "TRACKING", "object_class": "vehicle",
    })


class MarchValidationTests(unittest.TestCase):
    def test_confirmation_does_not_span_a_long_tracking_gap(self):
        events, _ = summarize(north_samples([100, 200, 801]))
        self.assertEqual(events.confirm.tolist(), [MISSING])

    def test_cutoff_includes_events_available_at_the_origin(self):
        events, _ = summarize(north_samples([100, 200, 700]))
        self.assertEqual(events.confirm.tolist(), [700])
        self.assertEqual(events.available.tolist(), [900])
        self.assertEqual(visible_counts(events.available.to_numpy(), events.arm.to_numpy(), 899, 4).sum(), 0)
        self.assertEqual(visible_counts(events.available.to_numpy(), events.arm.to_numpy(), 900, 4).sum(), 1)

    def test_float_millisecond_timestamps_outside_zones_create_no_event(self):
        track = north_samples([100.0, 200.0, 300.0]).assign(lon_deg=0.0, lat_deg=0.0)
        events, ids = summarize(track)
        self.assertTrue(events.empty)
        self.assertEqual(ids.tolist(), [10])
