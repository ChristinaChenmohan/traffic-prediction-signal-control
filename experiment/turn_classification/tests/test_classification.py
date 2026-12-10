"""Regression checks using synthetic rows, separate from the real blind sample."""

from collections import Counter
import gzip
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from experiment.turn_classification.evaluate import compare, index_rows, read_reviews
from experiment.turn_classification.prepare_review import RAW_FIELDS, REVIEW_FIELDS, extract_tracks, write_rows
from experiment.turn_classification.sample import allocate, draw, systematic


def human(turn="left", vehicle="yes", entry="yes", exit_="yes", inlet="north"):
    return {"reviewer_id": "R1", "vehicle": vehicle, "inlet": inlet, "turn": turn,
            "entry_evidence": entry, "exit_evidence": exit_, "confidence": "high",
            "rationale": "Synthetic test judgment", "notes": ""}


def case(sid, turn="left", group="direct"):
    return {"sample_id": sid, "algorithm_turn": turn, "algorithm_inlet": "north", "sample_group": group}


def ready(*ids):
    return {sid: {"evidence_status": "ready", "sample_set": "TC-fixture"} for sid in ids}


class SampleTest(unittest.TestCase):
    def test_fixed_seed_stable_when_source_rows_reordered_and_rare_turn_not_repeated(self):
        pop = pd.DataFrame([
            {"object_id": i, "entry_arm": "north", "group": "direct",
             "turn": "right" if i == 1 else "straight", "source_day_utc": "2025-01-01",
             "entry_month_utc": "2025-01", "local_time_band": "10-15", "first_in_ms": i}
            for i in range(1, 80)
        ])
        selected, strata = draw(pop, seed=42)
        second, _ = draw(pop.sample(frac=1, random_state=9), seed=42)
        self.assertEqual(selected.object_id.tolist(), second.object_id.tolist())
        self.assertEqual(len(selected), 30)
        self.assertEqual(int(selected.algorithm_turn.eq("right").sum()), 1)
        self.assertEqual(float(strata.loc[strata.algorithm_turn.eq("right"), "inclusion_probability"].iloc[0]), 1)
        self.assertTrue(selected.object_id.is_unique)

    def test_inclusion_probability_counts_all_possible_phases(self):
        class FixedPhase:
            def __init__(self, phase):
                self.phase = phase

            def randrange(self, _):
                return self.phase

        counted = Counter()
        for phase in range(11):
            chosen = systematic(11, 4, FixedPhase(phase))
            counted.update(chosen)
            self.assertEqual(len(set(chosen)), 4)
        self.assertEqual(set(counted.values()), {4})
        self.assertEqual(len(counted), 11)
        self.assertEqual(allocate({"left": 3, "right": 1}, 6), {"left": 3, "right": 1})
        with self.assertRaises(ValueError):
            systematic(1, 2, random.Random(42))


class EvidenceTest(unittest.TestCase):
    def test_select_exact_ids_across_gzip_blocks_and_hide_source_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "day.csv.gz"
            with gzip.open(raw, "wt", encoding="utf-8", newline="") as out:
                out.write(",".join(("object_id", *RAW_FIELDS, "object_class")) + "\r\n")
                for oid in (1, 2, 2, 2, 3, 20, 20, 21, 21, 22):
                    out.write(f"{oid},1,13,47,9,4,5,2,1,TRACKING,7,vehicle\r\n")
            with patch("experiment.turn_classification.prepare_review.READ_BYTES", 37):
                result = extract_tracks(raw, {2, 21, 22, 23})
            self.assertEqual({oid: len(points) for oid, points in result.items()}, {2: 3, 21: 2, 22: 1})
            self.assertEqual(set(result[2][0]), set(RAW_FIELDS))
            self.assertNotIn("object_class", result[2][0])


class EvaluationTest(unittest.TestCase):
    def test_pending_returns_no_agreement(self):
        results = compare({"TC001": case("TC001")}, ready("TC001"), {}, {})
        self.assertEqual(results["status"], "pending_manual_review")
        self.assertIsNone(results["metrics"])

    def test_evidence_insufficiency_unknown_and_vehicle_errors_have_separate_denominators(self):
        samples = index_rows([case("TC001"),
                              case("TC002", "straight", "observed_after_short_gap"),
                              case("TC003", "unknown", "unknown"),
                              case("TC004", "right"),
                              case("TC005", "u_turn", "u_turn")], "sample_id")
        votes = {sid: {"r1": judge, "r2": judge} for sid, judge in {
            "TC001": human("right"), "TC002": human("straight", exit_="no"),
            "TC003": human("straight"), "TC004": human("uncertain", vehicle="no"),
            "TC005": human("u_turn"),
        }.items()}
        out = compare(samples, ready(*samples), votes, {})
        self.assertEqual(out["status"], "manual_review_complete")
        overall = out["metrics"]["overall_sample"]
        self.assertEqual(overall["vehicle"]["manual_nonvehicle"], 1)
        self.assertEqual(overall["turn"]["manual_and_algorithm_labelled"], 2)
        self.assertEqual(overall["turn"]["agreement_among_labelled"], 0.5)
        self.assertEqual(overall["turn"]["indeterminate_after_complete_review"], 1)
        self.assertEqual(overall["turn"]["insufficient_entry_or_exit_evidence"], 1)
        self.assertEqual(overall["turn"]["algorithm_unknown_with_determinate_review"], 1)
        self.assertEqual(out["metrics"]["turn_confusion_3x3"]["counts"][2][0], 1)
        self.assertEqual(out["metrics"]["turn_confusion_3x3"]["pairs"], 1)

    def test_disagreeing_reviewers_need_an_independent_resolution(self):
        samples = {"TC001": case("TC001")}
        votes = {"TC001": {"r1": human("left"), "r2": human("right")}}
        result = compare(samples, ready(*samples), votes, {})
        self.assertEqual(result["metrics"]["overall_sample"]["turn"]["resolution_counts"], {"disagreement": 1})
        result = compare(samples, ready(*samples), votes, {"TC001": {"r3": human("left")}})
        self.assertEqual(result["metrics"]["overall_sample"]["turn"]["agreed"], 1)
        with self.assertRaises(ValueError):
            compare(samples, ready(*samples), votes, {"TC001": {"r1": human("left")}})

    def test_batch_and_id_join_reject_duplicate_and_unverified_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forms.csv"
            row = {**human(), "sample_id": "TC001", "sample_set": "TC-fixture", "evidence_status": "ready"}
            write_rows(path, [row], REVIEW_FIELDS)
            self.assertIn("r1", read_reviews([path], ready("TC001"))["TC001"])
            with self.assertRaises(ValueError):
                read_reviews([path, path], ready("TC001"))
            with self.assertRaises(ValueError):
                read_reviews([path], ready("TC002"))
            with self.assertRaises(ValueError):
                read_reviews([path], {"TC001": {"sample_set": "TC-other", "evidence_status": "ready"}})
            with self.assertRaises(ValueError):
                read_reviews([path], {"TC001": {"sample_set": "TC-fixture", "evidence_status": "raw_partition_missing"}})

