"""Shared directions, time convention and scoring for May selection and June evaluation."""
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARMS = ["east", "west", "south", "north"]
TARGETS = [f"{arm}_target_first_touch" for arm in ARMS]


def scores(actual, predicted):
    error = predicted - actual
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias_pred_minus_actual": float(error.mean()),
        "underprediction_pct": float(100 * (error < 0).mean()),
    }


def local_slot(index):
    return index.tz_convert("Europe/Vienna").strftime("%H:%M")
