"""Train six forecasting methods. Reads only A3 training and validation matrices."""
from pathlib import Path
import hashlib
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
import argparse
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data/training/sitpet_asof_v1"
TAG = "b12_train_validation_v1"

ARMS = ["east", "west", "south", "north"]
TARGETS = [f"{a}_target_first_touch" for a in ARMS]
schema = json.loads((DATA / "feature_schema.json").read_text(encoding="utf-8-sig"))
hashes = {}


def read(name):
    p = DATA / (name + ".csv.gz")
    hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    frame = pd.read_csv(p, index_col=0)
    frame.index = pd.to_datetime(frame.index, utc=True)
    if not (frame.index.is_unique and frame.index.is_monotonic_increasing):
        raise ValueError('Check failed: frame.index.is_unique and frame.index.is_monotonic_increasing')
    if not (np.isfinite(frame.to_numpy(float)).all()):
        raise ValueError('Check failed: np.isfinite(frame.to_numpy(float)).all()')
    return frame


def scores(y, pred):
    err = pred - y
    return dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt(np.mean(err**2))),
                bias_pred_minus_actual=float(err.mean()), underprediction_pct=float(100*(err < 0).mean()))


def local_slot(index):
    local = index.tz_convert("Europe/Vienna")
    return local.strftime("%H:%M")


def run(output):
    MODELS = output / "models" / TAG
    RESULTS = output / "results" / "forecast_may"
    if MODELS.exists() or RESULTS.exists():
        raise FileExistsError("Use a fresh experiment tag or archive the prior run first.")
    splits = {}
    for split, months in [("train", [1, 2, 3, 4]), ("validation", [5])]:
        raw, std, y = (read(f) for f in [f"X_{split}_unscaled", f"X_{split}_standardized", f"y_{split}"])
        if not (raw.index.equals(y.index) and std.index.equals(y.index)):
            raise ValueError('Check failed: raw.index.equals(y.index) and std.index.equals(y.index)')
        if not (raw.columns.tolist() == std.columns.tolist() == schema['selected_columns']):
            raise ValueError("Check failed: raw.columns.tolist() == std.columns.tolist() == schema['selected_columns']")
        if not (y.columns.tolist() == TARGETS and y.index.month.isin(months).all()):
            raise ValueError('Check failed: y.columns.tolist() == TARGETS and y.index.month.isin(months).all()')
        splits[split] = (raw, std, y)
    xt, zt, yt = splits["train"]
    xv, zv, yv = splits["validation"]
    threshold = float(yt.sum(axis=1).quantile(.8))
    slots = yt.sum(axis=1).groupby(local_slot(yt.index)).agg(["size", "mean"])
    eligible = slots.loc[slots["size"] >= 30].sort_values("mean", ascending=False)
    peak_slots = sorted(eligible.head(int(np.ceil(len(eligible)*.2))).index)
    masks = {"overall":np.ones(len(yv), dtype=bool), "high_volume":(yv.sum(axis=1)>=threshold).to_numpy(),
             "peak_clock":np.asarray(local_slot(yv.index).isin(peak_slots))}
    for mask in masks.values():
        if not (mask.any()):
            raise ValueError('Check failed: mask.any()')
    # Each trainable algorithm fits the same four independent direction targets.
    last = [f"past_15m_{a}_confirmed" for a in ARMS]
    # Pure column selection with a standard sklearn transform as the prediction step.
    candidates = {
        "persistence": ("unscaled", [({}, ColumnTransformer([("last", "passthrough", last)]))]),
        "linear": ("standardized", [({}, LinearRegression())]),
        "knn": ("standardized", [(dict(n_neighbors=k, weights=w), KNeighborsRegressor(n_neighbors=k, weights=w))
                                  for k in (3,5,10,20) for w in ("uniform","distance")]),
        "tree": ("unscaled", [(dict(max_depth=d,min_samples_leaf=l), DecisionTreeRegressor(max_depth=d,min_samples_leaf=l,random_state=42))
                              for d in (3,5,8) for l in (5,20)]),
        "rf": ("unscaled", [(dict(n_estimators=120,max_depth=d,min_samples_leaf=l), RandomForestRegressor(n_estimators=120,max_depth=d,min_samples_leaf=l,n_jobs=3,random_state=42))
                            for d in (6,12,None) for l in (2,10)]),
        "xgb": ("unscaled", [(dict(n_estimators=n,max_depth=d,learning_rate=.05), XGBRegressor(n_estimators=n,max_depth=d,learning_rate=.05,objective="reg:squarederror",tree_method="hist",random_state=42,n_jobs=3))
                             for d in (2,4,6) for n in (80,180)])
    }
    MODELS.mkdir(parents=True)
    RESULTS.mkdir(parents=True)
    metrics, trials, predictions, winners = [], [], [], {}
    for name,(variant,configs) in candidates.items():
        train,val = (xt,xv) if variant=="unscaled" else (zt,zv)
        best = np.inf
        for params, estimator in configs:
            start=time.perf_counter()
            model = estimator if name=="persistence" else MultiOutputRegressor(estimator)
            model.fit(train,yt)
            def forecast(m):
                a = m.transform(val) if name=="persistence" else m.predict(val)
                return np.maximum(np.asarray(a,dtype=float),0)
            pred = forecast(model)
            if not (pred.shape == yv.shape and np.isfinite(pred).all()):
                raise ValueError('Check failed: pred.shape == yv.shape and np.isfinite(pred).all()')
            score = scores(yv.to_numpy(),pred)["mae"]
            trials.append(dict(model=name,params=json.dumps(params),validation_mae=score,seconds=time.perf_counter()-start))
            if score < best:
                best, chosen, bestpred, chosen_params = score, model, pred, params
        artifact = MODELS / f"{name}.joblib"
        joblib.dump(dict(estimator=chosen, input_variant=variant,columns=train.columns.tolist(),targets=TARGETS,
                         method="transform" if name=="persistence" else "predict",clip_min=0), artifact, compress=3)
        saved = joblib.load(artifact)
        np.testing.assert_allclose(forecast(saved["estimator"]),bestpred)
        winners[name] = dict(input_variant=variant,parameters=chosen_params)
        for subset,mask in masks.items():
            for i,arm in enumerate(["all"]+ARMS):
                ys,ps = yv.to_numpy()[mask],bestpred[mask]
                if i: ys,ps = ys[:,i-1],ps[:,i-1]
                metrics.append(dict(model=name,subset=subset,approach=arm,windows=int(mask.sum()),**scores(ys,ps)))
        for i,arm in enumerate(ARMS):
            predictions.append(pd.DataFrame(dict(origin_timestamp_utc=yv.index,model=name,approach=arm,actual=yv.iloc[:,i].to_numpy(),
                                                 predicted=bestpred[:,i],high_volume=masks["high_volume"],peak_clock=masks["peak_clock"])))
        print(name,round(best,4),chosen_params,flush=True)
    frame = pd.DataFrame(metrics)
    frame.to_csv(RESULTS/"metrics.csv",index=False)
    pd.concat(predictions).to_csv(RESULTS/"validation_predictions.csv.gz",index=False)
    pd.DataFrame(trials).to_csv(RESULTS/"tuning.csv",index=False)
    manifest=dict(data_sha256=hashes,train_rows=len(yt),validation_rows=len(yv),peak_total_threshold=threshold,
                  peak_definition="Train 80th percentile of total target; validation actual total >= threshold (evaluation only).",
                  clock_definition="Top 20% of Europe/Vienna quarter-hour slots by mean training total, among slots with >=30 observations.",
                  peak_clock_slots=peak_slots,chosen=winners,selection="minimum overall validation MAE; first candidate breaks ties",
                  versions=dict(python=platform.python_version(),sklearn=sklearn.__version__,xgboost=xgboost.__version__,numpy=np.__version__,pandas=pd.__version__,joblib=joblib.__version__))
    (RESULTS/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print(frame.loc[frame.approach=="all"].round(3).to_string(index=False),flush=True)
    print("Peak total:",threshold,"Clock slots:",peak_slots,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        parser = argparse.ArgumentParser()
        parser.add_argument("--output", type=Path, required=True, help="Fresh experiment destination")
        run(parser.parse_args().output.resolve())
