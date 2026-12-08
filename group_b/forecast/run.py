import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import pandas as pd

from group_b.forecast.training.data_and_metrics import run_predict
from group_b.forecast.training.prepare_data import package_data
from group_b.forecast.training.test import evaluate_june
from group_b.forecast.training.train import train
from group_b.forecast.training.validate import validate


ROOT = Path(__file__).resolve().parents[2]
STAGES = {"prepare": package_data, "train": train, "validate": validate, "test": evaluate_june}

MODEL = Path(__file__).with_name("xgb.joblib")


@lru_cache(maxsize=2)
def load_model(path):
    return joblib.load(path)


def predict_flows(features, model_path=MODEL):
    model = load_model(Path(model_path).resolve())
    expected = model["features"]
    if set(features) != set(expected):
        raise ValueError("Provide the 59 traffic and calendar features used during training.")
    data = pd.DataFrame([features], columns=expected)
    prediction = run_predict(model, data)[0]
    return {name: float(value) for name, value in zip(model["targets"], prediction)}


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the 15-minute traffic forecast")
    parser.add_argument("stage", nargs="?", default="all", choices=["all", *STAGES])
    parser.add_argument("--input", type=Path, help="Predict once from a JSON feature row")
    parser.add_argument("--data", type=Path, default=ROOT / "data/model_data")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/forecast")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.input is not None:
        features = json.loads(args.input.read_text(encoding="utf-8-sig"))
        print(json.dumps(predict_flows(features), indent=2))
        return
    if args.workers < 1:
        parser.error("Worker count must be positive")
    if args.stage == "all" and any(args.output.glob("*")):
        parser.error("Choose an empty output directory for a complete forecast run.")
    stages = STAGES.values() if args.stage == "all" else [STAGES[args.stage]]
    for stage in stages:
        stage(args)


if __name__ == "__main__":
    main()
