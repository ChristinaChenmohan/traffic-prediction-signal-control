"""Focused regression checks for the independent oracle and official CLI scenarios."""

import os
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from experiment.turn_leakage.audit import AVAILABLE, FEATURES, QUARTER, ROOT, as_of, ledger_times
from experiment.turn_leakage.raw_replay import compare_cells, visible
from experiment.turn_leakage.scenarios import run_scenarios


class IndependentOracleTest(unittest.TestCase):
    def test_ledger_checks_distinguish_exit_confirmation_end_and_availability(self):
        record = {
            "object_id": 1, "source_day_utc": "2025-05-01", "entry_arm": "north", "exit_arm": "east",
            "turn": "left", "first_in_ms": 1000, "first_out_ms": 1500, "outlet_confirmed_at_ms": 1600,
            "track_end_ms": 2000, AVAILABLE: 2200, "repair_method": None, "repair_evidence_at_ms": None,
        }
        ledger = pd.DataFrame([record, record | {"object_id": 2, AVAILABLE: 2199}])
        patches = ledger.iloc[:0]
        _, result = ledger_times(ledger, patches)
        self.assertEqual(result["violations"]["ordinary_missing_or_reordered_outlet"], 0)
        self.assertEqual(result["violations"]["availability_earlier_or_later_than_archived_rule"], 1)
        self.assertEqual(result["examples"]["availability_earlier_or_later_than_archived_rule"], [2])

    def test_equality_late_confirmation_and_attribution_to_original_bucket(self):
        t = 1_747_566_000_000
        self.assertEqual(t % QUARTER, 0)
        index = {
            (t - QUARTER, "east_left"): [t - 1, t, t + 1],
            (t, "west_right"): [t + 500],
        }
        current = dict(zip(FEATURES, as_of(index, t)))
        later = dict(zip(FEATURES, as_of(index, t + QUARTER)))
        self.assertEqual(current["past_15m_east_left"], 2)
        self.assertEqual(current["past_15m_west_right"], 0)
        self.assertEqual(later["past_30m_east_left"], 3)
        self.assertEqual(later["past_15m_west_right"], 1)
        self.assertEqual(dict(zip(FEATURES, as_of(index, t))), current)

    def test_raw_comparison_keeps_id_level_change_even_if_counts_cancel(self):
        t = 1_747_566_000_000
        earlier = ("north", "left", t - 1_000, t)
        base = visible({10: earlier, 11: ("north", "left", t - 1, t + 1)}, t)
        prefix = visible({12: earlier}, t)
        self.assertEqual(set(base), {10})
        self.assertEqual(set(prefix), {12})
        self.assertEqual(compare_cells(prefix, base, t), [])
        self.assertNotEqual(prefix, base)

    def test_raw_middle_and_outer_edges(self):
        t = 1_747_566_000_000
        observed = {
            1: ("west", "straight", t - 4 * QUARTER - 1, t),
            2: ("west", "straight", t - 4 * QUARTER, t),
            3: ("west", "straight", t - QUARTER, t),
            4: ("west", "straight", t, t),
            5: ("west", "straight", t - 1, t + 1),
        }
        self.assertEqual(set(visible(observed, t)), {2, 3})
        self.assertEqual(compare_cells(visible(observed, t), {}, t), [
            {"field": "past_60m_west_straight", "actual": 1, "expected": 0},
            {"field": "past_15m_west_straight", "actual": 1, "expected": 0},
        ])


class OfficialBoundaryTest(unittest.TestCase):
    def test_official_cli_scenarios(self):
        formal = Path(os.environ.get("TURN_AUDIT_FORMAL_ROOT", ROOT)).resolve()
        if not (formal / "group_b/forecast/training/prepare_data.py").is_file():
            self.skipTest("official forecast source absent; set TURN_AUDIT_FORMAL_ROOT on an older checkout")
        (ROOT / "runs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="turn-leakage-tests-", dir=ROOT / "runs") as tmp:
            result = run_scenarios(formal, Path(tmp))
        for case in result["checks"]:
            with self.subTest(case=case["name"]):
                self.assertEqual(case["observed"], case["expected"])


if __name__ == "__main__":
    unittest.main()

