"""Shared feature definitions, split checks, and scoring."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("east", "west", "south", "north")
TURNS = ("left", "straight", "right")
TARGETS = [f"{a}_{t}" for a in ARMS for t in TURNS]
LAGS = (4, 3, 2, 1)
HISTORY = [f"past_{15*lag}m_{target}" for lag in LAGS for target in TARGETS]
ORIGIN = "origin_timestamp_utc"
INTERVAL_MS = 900_000
SPLITS = {"train": (1, 4), "validation": (5, 5), "test": (6, 6)}
STAMP = "entry_bin_utc"
EVIDENCE = "movement_available_at_ms_assumed"


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ms(index):
    return index.as_unit("ms").asi8


def frame(path):
    data = pd.read_csv(path, index_col=0)
    data.index = pd.DatetimeIndex(pd.to_datetime(data.index, utc=True), name=ORIGIN)
    if (
        not data.index.is_unique
        or not data.index.is_monotonic_increasing
        or not np.isfinite(data.to_numpy()).all()
    ):
        raise ValueError(f"Invalid index or missing values in {path}")
    return data


def read_split(root, schema, split):
    p = root / "dataset"
    px, py = p / f"X_{split}.csv.gz", p / f"y_{split}.csv.gz"
    assert sha256(px) == schema["splits"][split]["X_sha256"]
    assert sha256(py) == schema["splits"][split]["y_sha256"]
    x, y = frame(px), frame(py)
    assert list(x) == schema["features"] and list(y) == TARGETS and x.index.equals(y.index)
    lo, hi = SPLITS[split]
    assert x.index.month.isin(range(lo, hi + 1)).all()
    return x, y


def measures(y, p):
    delta = p - y
    return {
        "mae": float(np.abs(delta).mean()),
        "rmse": float(np.sqrt((delta**2).mean())),
        "bias": float(delta.mean()),
        "mean_actual": float(y.mean()),
    }


def run_predict(model, x):
    prediction = (
        model["estimator"].predict(x) if model["estimator"] is not None else x[HISTORY[-12:]].to_numpy()
    )
    prediction = np.maximum(np.asarray(prediction, dtype=float), 0)
    assert prediction.shape == (len(x), len(TARGETS)) and np.isfinite(prediction).all()
    return prediction


def standardized(model, continuous):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        ColumnTransformer([("scale", StandardScaler(), continuous)], remainder="passthrough"), model
    )


def output_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path, required=True)
    return parser
