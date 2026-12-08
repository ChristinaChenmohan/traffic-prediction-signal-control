"""Fit every candidate using January-April and save it for May validation."""

import math
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
import xgboost

from .data_and_metrics import TARGETS, load_json, output_parser, read_split, save_json, sha256


def configs(workers, continuous):
    from ..models.knn_regression import candidates as knn
    from ..models.linear_regression import candidates as linear
    from ..models.persistence import candidates as persistence
    from ..models.random_forest import candidates as rf
    from ..models.decision_tree import candidates as tree
    from ..models.xgboost_model import candidates as xgb

    recipes = {"persistence": persistence, "linear": linear, "knn": knn, "tree": tree, "rf": rf, "xgb": xgb}
    for name, factory in recipes.items():
        yield name, factory(workers, continuous)


def train(args):
    root = args.output.resolve()
    schema_path = root / "dataset" / "schema.json"
    schema = load_json(schema_path)
    x, y = read_split(root, schema, "train")
    trials = root / "training_candidates"
    trials.mkdir()
    candidates = []
    with threadpool_limits(limits=1), joblib.parallel_backend("threading"):
        for name, recipes in configs(args.workers, schema["standardize"]):
            for number, (params, model) in enumerate(recipes, start=1):
                if model is not None:
                    model.fit(x, y)
                bundle = {
                    "model": name,
                    "estimator": model,
                    "features": list(x),
                    "targets": TARGETS,
                    "clip_min": 0,
                    "fit_split": "train",
                }
                filename = f"{name}_{number:02d}.joblib"
                path = trials / filename
                joblib.dump(bundle, path, compress=3)
                candidates.append(
                    {"model": name, "parameters": params, "file": filename, "sha256": sha256(path)}
                )
                print(f"trained {filename} {params}", flush=True)

    volume = y.sum(axis=1)
    local_time = y.index.tz_convert("Europe/Vienna").strftime("%H:%M")
    slots = volume.groupby(local_time).agg(["size", "mean"])
    high = slots.loc[slots["size"] >= 30].sort_values("mean", ascending=False)
    save_json(
        root / "training_candidates.json",
        {
            "candidates": candidates,
            "train_end": x.index[-1].isoformat(),
            "dataset_schema_sha256": sha256(schema_path),
            "training_volume_80th_percentile": float(volume.quantile(0.8)),
            "training_peak_clock_slots": sorted(high.head(math.ceil(len(high) * 0.2)).index),
            "environment": {
                "python": platform.python_version(),
                "scikit-learn": sklearn.__version__,
                "xgboost": xgboost.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "joblib": joblib.__version__,
            },
        },
    )


if __name__ == "__main__":
    parser = output_parser(__doc__)
    parser.add_argument("--workers", type=int, default=6)
    train(parser.parse_args())
