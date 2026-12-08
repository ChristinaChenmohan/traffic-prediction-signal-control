"""Compare five timing models on February to May traffic using 180-second cycles."""

import argparse
from functools import lru_cache
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from group_b.forecast.training.data_and_metrics import TARGETS
from group_b.timing.sumo import replay as timing
from group_b.timing.models import knn_regression, mlp_regression, random_forest
from group_b.timing.models import support_vector_regression, xgboost_model
from group_b.timing.sumo.allocations import CYCLE_SECONDS, MAX_GREEN, search_allocation
from group_b.timing.sumo.scene import ARMS, CH, phases


ROOT = Path(__file__).resolve().parents[2]

MODEL = Path(__file__).with_name("svr.joblib")
QUEUES = [f"queue_{arm}" for arm in ARMS]


@lru_cache(maxsize=5)
def load_model(path):
    return joblib.load(path)


def choose_green_times(forecast, queues, model_path=MODEL):
    if set(forecast) != set(TARGETS) or set(queues) != set(QUEUES):
        raise ValueError("Provide all 12 forecast movements and all four queues.")
    bundle = load_model(Path(model_path).resolve())

    def score(allocations):
        rows = [forecast | queues | dict(zip(CH, greens)) for greens in allocations]
        return bundle["model"].predict(pd.DataFrame(rows, columns=bundle["model_features"]))

    return search_allocation(score)


def apply_green_times(sumo, allocation, signal_map, signal_id="J"):
    schedule = phases(signal_map, allocation)
    program = sumo.trafficlight.Logic(
        "adaptive", 0, 0, [sumo.trafficlight.Phase(seconds, state) for seconds, state in schedule]
    )
    sumo.trafficlight.setProgramLogic(signal_id, program)
    sumo.trafficlight.setProgram(signal_id, "adaptive")
    sumo.trafficlight.setPhase(signal_id, 0)
    sumo.trafficlight.setPhaseDuration(signal_id, schedule[0][0])


def sample_episodes(origins, forecast, month, args):
    count = args.val_episodes if month == 5 else args.train_per_month
    if len(origins) < count:
        raise ValueError(f"Month {month} has only {len(origins)} eligible hours")
    hourly = forecast.resample("h").sum().loc[origins]
    demand = hourly.sum(axis=1).rank(pct=True)
    north_left = hourly.north_left.rank(pct=True)

    high_left = list(north_left.sort_values(ascending=False, kind="stable").index[: max(1, count // 4)])
    rest = demand.drop(high_left).sort_values(kind="stable")
    positions = np.linspace(0, len(rest) - 1, count - len(high_left)).astype(int)
    times = sorted(high_left + list(rest.index[positions]))

    return [
        {
            "origin": origin,
            "key": f"{month:02d}_{i:02d}",
            "seed": 410 + 100 * month + i,
            "split": "validation" if month == 5 else "train",
        }
        for i, origin in enumerate(times)
    ]


def fit_models(root, models, *, resume=False):
    training = pd.read_csv(root / "training_counterfactuals.csv")
    safe = training.loc[
        (training.episode_collision_warning_count == 0)
        & (training.episode_teleport_warning_count == 0)
    ]
    expected_actions = len(timing.settings(root)[0]["actions"])
    if len(safe) < 0.75 * len(training) or safe.action.nunique() != expected_actions:
        raise RuntimeError("Too many training simulations reported a collision or teleport")
    scale = safe.sim_cost.std()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training costs need to vary. Increase the training sample.")
    mean = safe.sim_cost.mean()
    y = (safe.sim_cost - mean) / scale
    (root / "models").mkdir(exist_ok=True)

    for name, model in models.items():
        artifact = root / "models" / f"{name}.joblib"
        if resume and artifact.is_file():
            print(f"Reusing trained {name}", flush=True)
            continue
        print(f"Fitting {name} on {len(safe)} simulations", flush=True)
        features = safe[timing.FEATURES]
        with threadpool_limits(limits=1):
            model.fit(features, y)
        temporary = artifact.with_suffix(".tmp")
        joblib.dump(
            {
                "model": model,
                "cost_std": scale,
                "cost_mean": mean,
                "features": timing.FEATURES,
                "model_features": features.columns.tolist(),
            },
            temporary,
        )
        temporary.replace(artifact)
        print(f"Trained {name}", flush=True)


def replay_model(root, episode, name):
    spec, _ = timing.settings(root)
    model = timing.load_model(root, name)

    def choose(window, queues):
        if window == 0:
            return spec["first_wave_reference"]

        def predict(allocations):
            rows = [timing.score(episode["forecast"][window], queues, plan) for plan in allocations]
            features = pd.DataFrame(rows, columns=timing.FEATURES)
            return model.predict(features)

        return search_allocation(predict)

    with threadpool_limits(limits=1):
        rows = timing.run(root, episode, name, 4, choose, measure_north_left=True)
    return rows[1:]


def replay_episode(root, episode, methods):
    return [row for method in methods for row in replay_model(root, episode, method)]


def summarize(root, rows, methods, *, full=False):
    replay = pd.DataFrame(rows).sort_values(["key", "method", "window_index"])
    timing.write_csv(replay, root / "may_rollouts_15min.csv", index=False)
    summary = replay.groupby("method").agg(
        hours=("key", "nunique"),
        windows=("window_index", "size"),
        planned_cars=("planned_cars", "sum"),
        car_wait_seconds=("vehicle_wait_seconds", "sum"),
        mean_end_queue=("end_queue", "mean"),
        north_left_wait_seconds=("north_left_wait_seconds", "sum"),
        north_left_mean_end_queue=("north_left_end_queue", "mean"),
        collision_warnings=("episode_collision_warning_count", "max"),
        teleport_warnings=("episode_teleport_warning_count", "max"),
    )
    summary["wait_seconds_per_planned_car"] = summary.car_wait_seconds / summary.planned_cars
    summary["selection_cost"] = summary.car_wait_seconds + timing.END_WEIGHT * summary.mean_end_queue * summary.windows
    summary["eligible"] = (summary.collision_warnings == 0) & (summary.teleport_warnings == 0)
    summary = summary.sort_values(["eligible", "selection_cost"], ascending=[False, True])
    timing.write_csv(summary, root / "may_model_comparison.csv")
    finalists = list(summary.index[summary.eligible][:2])
    filename = "may_selection.json" if full else "quick_selection.json"
    timing.atomic_json(root / filename, {
        "models": list(methods),
        "selected_model": finalists[0] if finalists else None,
        "full_hours": full,
        "validation_hours": int(summary.hours.iloc[0]),
        "validation_windows_per_model": int(summary.windows.iloc[0]),
        "selection_metric": "Vehicle waiting seconds plus 60 seconds per vehicle left queued at each window end.",
        "shortlist": finalists,
        "cycle_seconds": CYCLE_SECONDS,
        "green_caps": dict(zip(timing.CH, MAX_GREEN)),
        "test_month_accessed": False,
    })
    print(summary.round(2).to_string(), flush=True)
    if not finalists:
        raise RuntimeError("No model passed the collision and teleport checks")
    print("Selected" if full else "Shortlist:", finalists[0] if full else ", ".join(finalists), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Choose green times once from a JSON input")
    parser.add_argument("--model", type=Path, default=MODEL, help="Optional model for an input JSON")
    parser.add_argument("--traffic", type=Path, default=ROOT / "runs/forecast", help="Existing traffic forecast run")
    parser.add_argument("--data", type=Path, default=ROOT / "data/model_data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--runtime", type=Path, help="Optional SUMO binary installation directory")
    parser.add_argument("--sample", action="store_true", help="Run a sampled comparison")
    parser.add_argument("--prepare-only", action="store_true", help="Build and check inputs, then stop")
    parser.add_argument("--train-per-month", type=int, help="Sampled mode only (default: 12)")
    parser.add_argument("--val-episodes", type=int, help="Sampled mode only (default: 24)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.input is not None:
        data = json.loads(args.input.read_text(encoding="utf-8-sig"))
        forecast = data.get("forecast")
        if forecast is None:
            from group_b.forecast.run import predict_flows

            forecast = predict_flows(data["features"])
        allocation = choose_green_times(forecast, data["queues"], args.model)
        print(json.dumps(dict(zip(CH, allocation)), indent=2))
        return
    args.full = not args.sample
    if args.full and (args.train_per_month is not None or args.val_episodes is not None):
        parser.error("Episode counts require --sample")
    if args.train_per_month is None:
        args.train_per_month = 12
    if args.val_episodes is None:
        args.val_episodes = 24
    if min(args.workers, args.train_per_month, args.val_episodes) < 1:
        parser.error("Worker and episode counts must be positive")

    if args.output is None:
        args.output = ROOT / "runs" / ("timing_sample" if args.sample else "timing")
    root = args.output.resolve()
    spec = root / "pilot_inputs.json"
    settings_path = root / "quick_settings.json"
    settings = {
        "train_per_month": args.train_per_month,
        "val_episodes": args.val_episodes,
        "traffic": str(args.traffic.resolve()),
        "data": str(args.data.resolve()),
        "green_caps": list(MAX_GREEN),
    }
    if args.full:
        settings["full_hours"] = True
    if settings_path.exists():
        if timing.result_json(settings_path) != settings:
            parser.error("This output directory has different settings. Use a new --output.")
    elif spec.exists():
        parser.error("This output directory belongs to another timing run. Use a new --output.")
    else:
        root.mkdir(parents=True, exist_ok=True)
        timing.atomic_json(settings_path, settings)

    if not spec.exists():
        for source in ("dataset/X_train.csv.gz", "dataset/y_train.csv.gz", "dataset/X_validation.csv.gz", "models/xgb.joblib"):
            if not (args.traffic / source).is_file():
                parser.error(f"Missing {args.traffic / source}. Run group_b/forecast/run.py first.")
        selector = None if args.full else sample_episodes
        timing.prepare(args, select_episodes=selector)
    inputs, _ = timing.settings(root)
    if inputs.get("full_hours", False) != args.full or not inputs.get("flexible_allocations"):
        parser.error("Prepared inputs do not match this run mode. Use a new --output.")

    episodes = [e for e in inputs["episodes"] if e["split"] == "validation"]
    train_hours = len(inputs["episodes"]) - len(episodes)
    simulations = train_hours * len(inputs["train_decisions_per_episode"]) * len(inputs["actions"])
    print(f"Prepared {train_hours} training hours ({simulations} simulations) "
          f"and {len(episodes)} May validation hours", flush=True)
    if args.prepare_only:
        return
    if not (root / "training_counterfactuals.csv").is_file():
        timing.generate_training(args)
    models = {
        "mlp": mlp_regression.build(),
        "knn": knn_regression.build(),
        "svr": support_vector_regression.build(),
        "rf": random_forest.build(),
        "xgb": xgboost_model.build(),
    }
    methods = tuple(models)
    fit_models(root, models, resume=args.full)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = timing.collect(pool, root, "quick_mlp_svr", episodes, replay_episode, methods)
    summarize(root, rows, methods, full=args.full)


if __name__ == "__main__":
    main()
