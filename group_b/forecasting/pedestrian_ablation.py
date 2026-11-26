"""Paired XGBoost ablation on the January-April SIT-PET training split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBRegressor


def read_table(path):
    frame = pd.read_csv(path, index_col="origin_timestamp_utc")
    frame.index = pd.to_datetime(frame.index, utc=True)
    if not frame.index.is_unique or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Duplicate timestamps or invalid values in {path}")
    return frame.sort_index()


def predict(features, targets, train, validate, parameters):
    columns = []
    for name in targets:
        model = XGBRegressor(**parameters)
        model.fit(features.loc[train], targets.loc[train, name])
        columns.append(model.predict(features.loc[validate]))
    return np.maximum(np.column_stack(columns), 0)


def main(source, output):
    names = ["X_train_unscaled.csv.gz", "X_train_pedestrian.csv.gz", "y_train.csv.gz"]
    vehicle, people, targets = [read_table(source / name) for name in names]
    # Same lag and arm order as the earlier offline ablation.
    columns = [f"past_{lag}m_{arm}_pedestrian_crosswalk_entries"
               for lag in (15, 30, 45, 60) for arm in ("north", "east", "south", "west")]
    if not (vehicle.index.equals(people.index) and vehicle.index.equals(targets.index)
            and set(people.columns) == set(columns) and vehicle.shape == (7031, 27)
            and targets.shape[1] == 4 and (vehicle.index.year == 2025).all()
            and vehicle.index.month.max() == 4):
        raise ValueError("Unexpected input alignment, schema or time span")
    extended = vehicle.join(people[columns])
    params = dict(n_estimators=180, max_depth=4, learning_rate=.05, objective="reg:squarederror",
                  tree_method="hist", random_state=42, n_jobs=3)
    rows, daily = [], []
    for month in (3, 4):
        start = pd.Timestamp(year=2025, month=month, day=1, tz="UTC")
        train = vehicle.index + pd.Timedelta(minutes=15) <= start
        validate = vehicle.index.month == month
        threshold = targets.loc[train].sum(axis=1).quantile(.80)
        actual = targets.loc[validate]
        peak = actual.sum(axis=1) >= threshold
        errors = [np.abs(predict(f, targets, train, validate, params) - actual.to_numpy())
                  for f in (vehicle, extended)]
        for subset, mask in (("overall", np.ones(len(actual), dtype=bool)), ("high_volume", peak.to_numpy())):
            strides = [err[mask] for err in errors]
            first, second = [part.mean() for part in strides]
            rows.append(dict(month=month, subset=subset, train_windows=train.sum(), valid_windows=mask.sum(),
                             peak_threshold=threshold, baseline_mae=first, pedestrian_mae=second,
                             delta=second-first))
            diff = pd.Series((strides[1]-strides[0]).mean(axis=1), index=actual.index[mask])
            for day, samples in diff.groupby(diff.index.normalize()):
                daily.append(dict(month=month, subset=subset, date_utc=day.date(), windows=len(samples),
                                  delta=samples.mean()))
    output.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(output/"metrics.csv", index=False)
    pd.DataFrame(daily).to_csv(output/"daily_paired.csv", index=False)
    metadata = dict(data_commit="485537350ba8e0b55fdc615cff845dc2cf859c3d", train_file_sha256={
        name: hashlib.sha256((source/name).read_bytes()).hexdigest() for name in names},
        xgboost_version=xgboost.__version__, parameters=params, additional_columns=columns,
        delta="pedestrian MAE minus baseline MAE", peak="Actual total >= training-fold 80th percentile")
    (output/"protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(scores.to_string(index=False))
    print(pd.DataFrame(daily).groupby(["month","subset"]).delta.agg(["count", lambda d:(d<0).sum()]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing the aligned training tables")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results/pedestrian_asof_ablation")
    args = parser.parse_args()
    main(args.source, args.output)
