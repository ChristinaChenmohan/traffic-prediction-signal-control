"""Evaluate blinded human judgments after joining to the private sample manifest."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from experiment.turn_classification.prepare_review import READY, REVIEW_FIELDS
from experiment.turn_classification.sample import ARMS, RESULTS, TURNS, file_sha, write_json

JUDGED_TURNS = (*TURNS, "u_turn")
CHOICES = {
    "vehicle": ("yes", "no", "uncertain"),
    "inlet": (*ARMS, "uncertain"),
    "turn": (*JUDGED_TURNS, "uncertain"),
    "entry_evidence": ("yes", "no", "uncertain"),
    "exit_evidence": ("yes", "no", "uncertain"),
    "confidence": ("high", "medium", "low"),
}
HUMAN_FIELDS = ("reviewer_id", *CHOICES, "rationale", "notes")


def load_csv(path, required):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        data = csv.DictReader(stream)
        if len(set(data.fieldnames or ())) != len(data.fieldnames or ()) or not set(required).issubset(data.fieldnames or ()):
            raise ValueError(f"Missing or duplicate columns in {path}")
        rows = []
        for row in data:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row {data.line_num} in {path}")
            rows.append({key: value.strip() for key, value in row.items()})
        return rows


def index_rows(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if not key or key in result:
            raise ValueError(f"Missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def read_reviews(paths, evidence):
    results = defaultdict(dict)
    for path in paths:
        for row in load_csv(path, REVIEW_FIELDS):
            if not any(row[field] for field in HUMAN_FIELDS):
                continue
            case, reviewer = row["sample_id"], row["reviewer_id"].casefold()
            if case not in evidence or not reviewer or not row["rationale"]:
                raise ValueError(f"{path}: invalid sample ID, reviewer or rationale: {case}")
            provenance = evidence[case]
            if row["sample_set"] != provenance["sample_set"]:
                raise ValueError(f"{path}: {case} belongs to another sample set")
            if row["evidence_status"] != READY or provenance["evidence_status"] != READY:
                raise ValueError(f"{path}: {case} does not have verified review evidence")
            for field, options in CHOICES.items():
                row[field] = row[field].lower()
                if row[field] not in options:
                    raise ValueError(f"{path}: {case}: invalid {field}={row[field]!r}")
            if reviewer in results[case]:
                raise ValueError(f"{path}: duplicate review by {reviewer!r} for {case}")
            results[case][reviewer] = row
    return results


def independent_value(review, field):
    value = review[field]
    if value == "uncertain":
        return None
    if field == "inlet" and (review["vehicle"] != "yes" or review["entry_evidence"] != "yes"):
        return None
    if field == "turn" and (review["vehicle"] != "yes" or review["inlet"] not in ARMS
                            or review["entry_evidence"] != "yes" or review["exit_evidence"] != "yes"):
        return None
    return value


def consensus(reviews, field, minimum, adjudication):
    if len(reviews) < minimum:
        return None, "pending"
    choices = [independent_value(row, field) for row in reviews]
    if choices[0] is not None and all(choices[0] == other for other in choices):
        return choices[0], "agreed"
    if adjudication is not None and (value := independent_value(adjudication, field)) is not None:
        return value, "adjudicated"
    return None, "disagreement" if len(set(value for value in choices if value is not None)) > 1 else "undetermined"


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def record_case(sample, evidence, reviewers, review_minimum, adjudication):
    reviews = list(reviewers.values())
    vehicle, vehicle_reason = consensus(reviews, "vehicle", review_minimum, adjudication)
    inlet = turn = None
    inlet_reason = turn_reason = vehicle_reason
    if evidence["evidence_status"] != READY:
        vehicle_reason = inlet_reason = turn_reason = "missing_verified_evidence"
    elif vehicle == "yes":
        inlet, inlet_reason = consensus(reviews, "inlet", review_minimum, adjudication)
        turn, turn_reason = consensus(reviews, "turn", review_minimum, adjudication)
        if inlet is None and turn is not None:
            turn, turn_reason = None, "inlet_unresolved"
    elif vehicle == "no":
        inlet_reason = turn_reason = "not_a_vehicle"
    elif len(reviews) >= review_minimum and vehicle_reason == "undetermined":
        inlet_reason = turn_reason = "vehicle_undetermined"
    return {
        "sample_id": sample["sample_id"], "reviewer_count": len(reviews),
        "complete": len(reviews) >= review_minimum,
        "inlet_for_stratum": sample["algorithm_inlet"], "algorithm_turn": sample["algorithm_turn"],
        "group": sample["sample_group"], "evidence_status": evidence["evidence_status"],
        "vehicle": vehicle, "vehicle_resolution": vehicle_reason,
        "inlet": inlet, "inlet_resolution": inlet_reason,
        "turn": turn, "turn_resolution": turn_reason,
        "insufficient_entry_or_exit_evidence": vehicle == "yes" and turn is None and any(
            row["entry_evidence"] != "yes" or row["exit_evidence"] != "yes" for row in reviews),
        "human_rationales": [row["rationale"] for row in reviews]
        + ([adjudication["rationale"]] if adjudication else []),
    }


def metrics(cases):
    labelled = [c for c in cases if c["algorithm_turn"] in JUDGED_TURNS and c["turn"] in JUDGED_TURNS]
    determinate_vehicle = [c for c in cases if c["vehicle"] in ("yes", "no")]
    determinate_inlet = [c for c in cases if c["inlet"] in ARMS]
    completed = [c for c in cases if c["complete"]]
    vehicle_no = sum(c["vehicle"] == "no" for c in determinate_vehicle)
    same_inlet = sum(c["inlet_for_stratum"] == c["inlet"] for c in determinate_inlet)
    same_turn = sum(c["algorithm_turn"] == c["turn"] for c in labelled)
    same_movement = sum(c["inlet_for_stratum"] == c["inlet"] and c["algorithm_turn"] == c["turn"] for c in labelled)
    undetermined_vehicle = sum(c["vehicle"] is None for c in completed)
    undetermined_turn = sum(c["turn"] is None and c["vehicle"] != "no" for c in completed)
    needs_vehicle_turn = sum(c["vehicle"] != "no" for c in completed)
    return {
        "sampled": len(cases), "reviewed_at_least_once": sum(c["reviewer_count"] > 0 for c in cases),
        "complete_review_count": len(completed),
        "vehicle": {
            "independently_determined": len(determinate_vehicle), "manual_vehicle": len(determinate_vehicle) - vehicle_no,
            "manual_nonvehicle": vehicle_no,
            "agreement_among_determined": fraction(len(determinate_vehicle) - vehicle_no, len(determinate_vehicle)),
            "undetermined_among_completed": undetermined_vehicle,
            "undetermined_rate_among_completed": fraction(undetermined_vehicle, len(completed)),
            "resolution_counts": dict(Counter(c["vehicle_resolution"] for c in cases)),
        },
        "inlet": {"independently_determined": len(determinate_inlet), "agreed": same_inlet,
                  "disagreed": len(determinate_inlet) - same_inlet,
                  "agreement_among_determined": fraction(same_inlet, len(determinate_inlet))},
        "turn": {
            "independently_determined": sum(c["turn"] is not None for c in cases),
            "indeterminate_after_complete_review": undetermined_turn,
            "indeterminate_rate_after_complete_review_excluding_confirmed_nonvehicles":
                fraction(undetermined_turn, needs_vehicle_turn),
            "insufficient_entry_or_exit_evidence": sum(c["insufficient_entry_or_exit_evidence"] for c in completed),
            "resolution_counts": dict(Counter(c["turn_resolution"] for c in cases)),
            "algorithm_unknown_with_determinate_review": sum(c["algorithm_turn"] == "unknown" and c["turn"]
                                                             is not None for c in cases),
            "manual_and_algorithm_labelled": len(labelled), "agreed": same_turn,
            "disagreed": len(labelled) - same_turn,
            "agreement_among_labelled": fraction(same_turn, len(labelled)),
            "joint_inlet_and_turn_agreed": same_movement,
            "joint_inlet_and_turn_agreement": fraction(same_movement, len(labelled)),
        },
    }


def compare(samples, evidence, votes, adjudications, minimum=2):
    cases = []
    for sid, sample in samples.items():
        reviewers = votes.get(sid, {})
        adjudication = adjudications.get(sid, {})
        if adjudication and (
            len(adjudication) != 1 or len(reviewers) < 2 or set(adjudication) & set(reviewers)
            or not any(len({independent_value(r, field) for r in reviewers.values()}) > 1
                       for field in ("vehicle", "inlet", "turn"))
        ):
            raise ValueError(f"{sid}: adjudication requires differing judgments by two prior reviewers and a new reviewer")
        cases.append(record_case(sample, evidence[sid], reviewers, minimum,
                                 next(iter(adjudication.values()), None)))
    waiting = [case["sample_id"] for case in cases if not case["complete"]]
    disagreements = [
        case["sample_id"] for case in cases if any(
            case[field] == "disagreement" for field in ("vehicle_resolution", "inlet_resolution", "turn_resolution"))
    ]
    summary = {
        "status": ("pending_manual_review" if waiting else
                   "pending_adjudication" if disagreements else "manual_review_complete"),
        "minimum_human_reviews_per_sample": minimum,
        "single_reviewer_protocol": minimum == 1,
        "sample_size": len(samples),
        "human_judgments_received": sum(len(rows) for rows in votes.values()),
        "adjudications_received": sum(len(rows) for rows in adjudications.values()),
        "evidence_status_counts": dict(Counter(item["evidence_status"] for item in evidence.values())),
        "missing_or_incomplete_evidence": [sid for sid, item in evidence.items() if item["evidence_status"] != READY],
        "pending_manual_review_ids": waiting,
        "pending_adjudication_ids": disagreements,
        "metrics": None,
        "evaluation_scope": "Unweighted sample agreement with independent human judgments from the same public trajectories. "
                            "Published vehicle-only frame cannot measure false negatives or specificity. "
                            "No population accuracy estimate or claim of video ground truth.",
    }
    if not any(case["complete"] for case in cases):
        return summary
    usable = [case for case in cases if case["turn"] in TURNS and case["algorithm_turn"] in TURNS]
    errors = [case for case in cases if case["vehicle"] == "no"
              or (case["inlet"] is not None and case["inlet"] != case["inlet_for_stratum"])
              or (case["turn"] is not None and case["algorithm_turn"] in JUDGED_TURNS
                  and case["turn"] != case["algorithm_turn"])]
    summary["metrics"] = {
        "overall_sample": metrics(cases),
        "turn_confusion_3x3": {
            "rows": "human", "columns": "algorithm", "labels": TURNS, "pairs": len(usable),
            "counts": [[sum(c["turn"] == h and c["algorithm_turn"] == a for c in usable) for a in TURNS] for h in TURNS],
        },
        "by_algorithm_inlet": {arm: metrics([case for case in cases if case["inlet_for_stratum"] == arm])
                               for arm in ARMS},
        "by_classification_group": {group: metrics([case for case in cases if case["group"] == group])
                                    for group in sorted(set(case["group"] for case in cases))},
        "direct_vs_all_repairs": {
            "direct": metrics([case for case in cases if case["group"] == "direct"]),
            "repaired": metrics([case for case in cases if case["group"] not in ("direct", "unknown", "u_turn")]),
        },
        "error_cases": errors,
    }
    return summary


def evaluate(results, review_paths, adjudication_paths, minimum):
    sampling = json.loads((results / "sampling.json").read_text(encoding="utf-8"))
    manifest = results / "sample_manifest.csv"
    digest = file_sha(manifest)
    if digest != sampling["sample_manifest_sha256"]:
        raise ValueError("Sample manifest changed since the frozen draw")
    samples = index_rows(load_csv(manifest, ("sample_id", "algorithm_turn", "algorithm_inlet", "sample_group")),
                         "sample_id")
    evidence = index_rows(load_csv(results / "evidence_manifest.csv", ("sample_id", "sample_set", "evidence_status")),
                          "sample_id")
    if (
        samples.keys() != evidence.keys() or len(samples) != sampling["samples"]
        or any(row["sample_set"] != "TC-" + digest[:16] for row in evidence.values())
    ):
        raise ValueError("Evidence manifest is from another sample cohort")
    result = compare(samples, evidence, read_reviews(review_paths, evidence),
                     read_reviews(adjudication_paths, evidence), minimum)
    result["sampling"] = sampling
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--review", type=Path, action="append", default=[])
    parser.add_argument("--adjudication", type=Path, action="append", default=[])
    parser.add_argument("--min-reviewers", type=int, default=2, choices=(1, 2))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.results, args.review, args.adjudication, args.min_reviewers)
    output = args.output or args.results / "summary.json"
    write_json(output, result)
    print(f"{result['status']} | {result['sample_size']} samples | "
          f"{result['human_judgments_received']} human judgments | {output}")


if __name__ == "__main__":
    main()

