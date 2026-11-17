import tempfile
import unittest
from pathlib import Path

import pandas as pd


class RawSourceTests(unittest.TestCase):
    def test_source_search_ignores_git_lfs_pointer(self):
        from traffic_preprocessing.a3_events import locate_raw

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = (root / name for name in ("first", "second"))
            for directory in (first, second):
                directory.mkdir()
            name = "tracks_2025-01-01.csv.gz"
            (first / name).write_bytes(b"pointer")
            expected = second / name
            expected.write_bytes(b"correct-size")
            entry = {"name": name, "size_bytes": 12}
            self.assertEqual(locate_raw(entry, [first, second]), expected)


class AsOfHistoryTests(unittest.TestCase):
    def test_late_confirmation_only_changes_later_snapshots(self):
        from traffic_preprocessing.asof_pipeline import query_history

        times = pd.date_range("2025-01-01", periods=3, freq="15min", tz="UTC")
        base = times[0].value // 1_000_000
        grid = pd.DataFrame({"valid_target": [True, False, True]}, index=times)
        events = pd.DataFrame({
            "arm": ["east", "east"], "event_time_ms": [base + 800_000, base + 899_900],
            "confirmed_at_ms": [base + 899_800, base + 900_100],
            "available_at_ms": [base + 900_000, base + 900_300],
        })
        counts, _, _ = query_history(grid, events, (30, 15))
        self.assertEqual(counts.loc[times[1], "past_15m_east_confirmed"], 1)
        self.assertEqual(counts.loc[times[2], "past_30m_east_confirmed"], 2)
        self.assertTrue(pd.isna(counts.loc[times[2], "past_15m_east_confirmed"]))

    def test_split_warmup_and_rightmost_target_boundary(self):
        from traffic_preprocessing.asof_pipeline import split_metadata

        index = pd.DatetimeIndex(["2025-05-01 00:45", "2025-05-01 01:00",
                                  "2025-05-31 23:45", "2025-06-01 00:00"], tz="UTC")
        solution = {"splits": {
            "validation": ["2025-05-01T00:00:00Z", "2025-06-01T00:00:00Z"],
            "test": ["2025-06-01T00:00:00Z", "2025-07-01T00:00:00Z"],
        }, "bin_minutes": 15, "forecast_minutes": 15, "history_offsets_minutes": [60, 45, 30, 15]}
        split = split_metadata(index, solution)
        self.assertEqual(split.split.tolist(), ["validation", "validation", "validation", "test"])
        self.assertEqual(split.history_inside_split.tolist(), [False, True, True, False])
