"""Choose a trained timing plan and select its program in SUMO."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd


VEHICLE_ARMS = ("east", "west", "south", "north")
QUEUE_ARMS = ("north", "east", "south", "west")
TARGETS = [f"{arm}_{turn}" for arm in VEHICLE_ARMS for turn in ("left", "straight", "right")]
QUEUES = [f"queue_{arm}" for arm in QUEUE_ARMS]
GREEN_COLUMNS = [
    "north_straight_right",
    "north_south_left",
    "east_west_straight_right",
    "east_west_left",
]
# Filled from the final training configuration at packaging time.
ACTIONS = [
    [18, 11, 29, 18],
    [12, 17, 27, 20],
    [17, 12, 20, 27],
    [24, 14, 24, 14],
    [16, 22, 22, 16],
    [22, 16, 16, 22],
    [29, 18, 18, 11],
    [20, 27, 17, 12],
    [27, 20, 12, 17],
]
FIXED = 1
MODELS = ("svr", "knn", "xgb", "linear", "rf")


@lru_cache(maxsize=5)
def load_model(path):
    return joblib.load(path)


def choose_plan(forecast, queues, model="svr", run=None):
    """Return the SUMO program ID for one 15-minute decision."""
    if set(forecast) != set(TARGETS) or set(queues) != set(QUEUES):
        raise ValueError(
            "Provide forecasts for all 12 movements and queue counts for all four approaches."
        )
    if model == "fixed":
        return f"pilot_{FIXED}"
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}")
    if run is not None:
        model_path = Path(run).resolve() / "models" / f"{model}.joblib"
    elif model == "svr":
        model_path = Path(__file__).resolve().parents[1] / "artifacts" / "svr.joblib"
    else:
        raise ValueError("Supply --run for models other than the bundled SVR.")
    saved = load_model(model_path)
    rows = pd.DataFrame([forecast | queues | dict(zip(GREEN_COLUMNS, green)) for green in ACTIONS])
    if model == "linear":
        from ..models.ridge_regression import add_interactions

        add_interactions(rows)
    return f"pilot_{int(saved['model'].predict(rows[saved['model_features']]).argmin())}"


def apply_plan(sumo, program):
    """Apply the program through TraCI or libsumo at the decision boundary."""
    sumo.trafficlight.setProgram("J", program)
    sumo.trafficlight.setPhase("J", 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON with forecast and queues")
    parser.add_argument("--model", choices=(*MODELS, "fixed"), default="svr")
    parser.add_argument("--run", type=Path, help="Use a training output directory instead of the bundled SVR")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    print(choose_plan(data["forecast"], data["queues"], args.model, args.run))


if __name__ == "__main__":
    main()
