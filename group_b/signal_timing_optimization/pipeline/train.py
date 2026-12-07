"""Train and validate signal timing policies with SUMO."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from ..simulation.scene import (
    ARMS,
    TURNS,
    CH,
    CYCL,
    WINDOW,
    action_grid,
    make_network,
    phases,
    save,
    spanning_data,
    make_demand,
)

STAMP = "origin_timestamp_utc"
TARGETS = [f"{a}_{t}" for a in ("east", "west", "south", "north") for t in TURNS]
Q = [f"queue_{arm}" for arm in ARMS]
FEATURES = TARGETS + Q + list(CH)
ANCHOR = 3
SAMPLE = 5
END_WEIGHT = 60
TRAIN_WINDOWS = (1, 3)


def read(p):
    x = pd.read_csv(p, index_col=0)
    x.index = pd.to_datetime(x.index, utc=True)
    return x


def result_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def choose_blocks(blocks, month, n):
    grouped = {}
    for ts in blocks[month]:
        local = ts.tz_convert("Europe/Vienna")
        grouped.setdefault(local.date(), []).append(ts)
    days = list(grouped)
    if len(days) < n:
        raise ValueError(f"Insufficient days for month {month}: {len(days)}")
    choices = []
    for i, pos in enumerate(np.linspace(0, len(days) - 1, n, dtype=int)):
        stamps = grouped[days[pos]]
        desired = (8, 12, 16, 17, 9, 14)[i % 6]
        t = min(stamps, key=lambda x: abs(x.tz_convert("Europe/Vienna").hour - desired))
        choices.append(
            {
                "origin": t,
                "seed": 410 + month * 10 + i,
                "key": f"{month:02d}_{i}",
                "split": "validation" if month == 5 else "train",
            }
        )
    return choices


def prepare(args):
    root = args.output.resolve()
    spec = root / "pilot_inputs.json"
    if spec.exists():
        raise FileExistsError(spec)
    root.mkdir(parents=True, exist_ok=True)
    seg = root / "scene"
    m = make_network(seg, args.runtime)
    actions = action_grid(m)
    xs = args.traffic / "dataset"
    train, y = [read(xs / f"{k}_train.csv.gz") for k in ("X", "y")]
    may = read(xs / "X_validation.csv.gz")
    old = joblib.load(args.traffic / "models/xgb.joblib")
    expected = old["features"]
    assert train.columns.tolist() == may.columns.tolist() == expected
    fore = []
    for month in (2, 3, 4):
        earlier = train.index.month < month
        here = train.index.month == month
        model = MultiOutputRegressor(
            XGBRegressor(
                n_estimators=180,
                max_depth=6,
                learning_rate=0.05,
                objective="reg:squarederror",
                tree_method="hist",
                random_state=42,
                n_jobs=1,
            ),
            n_jobs=args.workers,
        )
        with threadpool_limits(1), joblib.parallel_backend("threading"):
            model.fit(train.loc[earlier], y.loc[earlier])
            p = model.predict(train.loc[here])
        fore.append(pd.DataFrame(np.maximum(p, 0), index=train.loc[here].index, columns=TARGETS))
        print(f"{month}: {here.sum()} rolling forecasts using earlier months", flush=True)
    fore.append(
        pd.DataFrame(np.maximum(old["estimator"].predict(may), 0), index=may.index, columns=TARGETS)
    )
    forecast = pd.concat(fore)
    assert forecast.index.is_unique and max(forecast.index.month) == 5
    pedestrian_months = []
    for month in range(2, 6):
        with ZipFile(args.data / f"2025-{month:02d}.zip") as bundle:
            with bundle.open("pedestrian_crosswalks_15min.csv.gz") as stream:
                pedestrian_months.append(pd.read_csv(stream, compression="gzip", index_col=0))
    pedestrian = pd.concat(pedestrian_months)
    pedestrian.index = pd.to_datetime(pedestrian.index, utc=True)
    features, blocks = spanning_data(forecast, pedestrian, all_hours=args.full)
    episodes = []
    for month in (2, 3, 4, 5):
        if args.full:
            origins = blocks[month]
            episodes.extend(
                {
                    "origin": origin,
                    "seed": 410 + 1000 * month + i,
                    "key": f"{month:02d}_{i:03d}",
                    "split": "validation" if month == 5 else "train",
                }
                for i, origin in enumerate(origins)
            )
        else:
            episodes.extend(
                choose_blocks(blocks, month, args.val_episodes if month == 5 else args.train_per_month)
            )
    # Carry the original date and every quarter-hour count through the handoff.
    paths = root / "demand"
    paths.mkdir(exist_ok=True)
    make_demand(paths, episodes, args.data, features)
    for e in episodes:
        start = e["origin"]
        e["forecast"] = (
            forecast.loc[pd.date_range(start, periods=4, freq="15min"), TARGETS]
            .round(6)
            .values.tolist()
        )
        e["origin"] = start.isoformat()
        e["local_origin"] = start.tz_convert("Europe/Vienna").isoformat()
    atomic_json(
        spec,
        {
            "episodes": episodes,
            "actions": actions,
            "action_columns": CH,
            "targets": TARGETS,
            "first_wave_reference": ANCHOR,
            "time_resolution": WINDOW,
            "cycle_seconds": CYCL,
            "train_decisions_per_episode": [1, 2, 3] if args.full else list(TRAIN_WINDOWS),
            "queue_sample_seconds": SAMPLE,
            "full_hours": args.full,
            "eligible_hours_by_month": {m: len(b) for m, b in blocks.items()},
            "source_cars": str(args.data),
            "source_people": str(args.data),
            "source_forecast": str(args.traffic),
            "test_month_accessed": False,
            "demand_definition": "Clocked known-turn entrance detections used as arrival proxy. Pedestrian counts placed evenly with seeded within-slot jitter. Dedicated three-lane illustrative geometry.",
        },
    )
    print(
        "Ready:", [(m, len(blocks[m])) for m in sorted(blocks)], len(episodes), len(actions), flush=True
    )


@lru_cache(maxsize=1)
def settings(root):
    j = result_json(root / "pilot_inputs.json")
    return j, result_json(root / "scene/signal_map.json")


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    save(temporary, value)
    temporary.replace(path)


def write_csv(frame, path, **options):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, **options)
    temporary.replace(path)


def collect(pool, root, stage, episodes, function, *items):
    directory = root / "checkpoints" / stage
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    pending = {}
    for episode in episodes:
        path = directory / (episode["key"] + ".json")
        if path.is_file():
            rows.extend(result_json(path))
        else:
            pending[pool.submit(function, root, episode, *items)] = path
    done = len(episodes) - len(pending)
    print(f"{stage}: {done}/{len(episodes)} episodes already complete", flush=True)
    for i, future in enumerate(as_completed(pending), done + 1):
        batch = future.result()
        atomic_json(pending[future], batch)
        rows.extend(batch)
        if i % 10 == 0 or i == len(episodes):
            print(f"{stage}: {i}/{len(episodes)} episodes complete", flush=True)
    return rows


def score(pred, queue, action):
    return [*pred, *queue, *action]


def get_q(s, arm_by_vehicle):
    q = [s.edge.getLastStepHaltingNumber(a + "_in") for a in ARMS]
    for veh in s.simulation.getPendingVehicles():
        j = arm_by_vehicle.get(veh.split(".", 1)[0])
        if j is not None:
            q[j] += 1
    return q


def run(root, episode, tag, horizon, chooser, *, retain_log=False):
    import libsumo as s

    inputs, map_ = settings(root)
    actions = inputs["actions"]
    compiled = [phases(map_, action) for action in actions]
    net = root / "scene/junction.net.xml"
    route = root / "demand" / (episode["key"] + ".rou.xml")
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    err = logs / f"{episode['key']}-{tag}.log"
    err.unlink(missing_ok=True)
    args = [
        "sumo",
        "-n",
        str(net),
        "-r",
        str(route),
        "--seed",
        str(episode["seed"]),
        "--collision.check-junctions",
        "true",
        "--collision.mingap-factor",
        "0",
        "--collision.action",
        "warn",
        "--intermodal-collision.action",
        "warn",
        "--time-to-teleport",
        "-1",
        "--no-step-log",
        "true",
        "--duration-log.disable",
        "true",
        "--error-log",
        str(err),
        "--no-warnings",
        "false",
        "--xml-validation",
        "never",
    ]
    if retain_log:
        args += ["--fcd-output", str(logs / f"{episode['key']}-{tag}.fcd.xml.gz")]
    s.start(args)
    result = []
    arm_by_vehicle = {a: i for i, a in enumerate(ARMS)}
    try:
        for j in range(horizon):
            initial = get_q(s, arm_by_vehicle)
            selected = chooser(j, initial)
            name = f"pilot_{selected}"
            plan = s.trafficlight.Logic(
                name, 0, 0, [s.trafficlight.Phase(t, code) for t, code in compiled[selected]]
            )
            s.trafficlight.setProgramLogic("J", plan)
            s.trafficlight.setProgram("J", name)
            s.trafficlight.setPhase("J", 0)
            s.trafficlight.setPhaseDuration("J", compiled[selected][0][0])
            assert s.trafficlight.getRedYellowGreenState("J") == compiled[selected][0][1]
            end = (j + 1) * WINDOW
            car_delay = np.zeros(4, dtype=float)
            people_delay = 0
            removed = 0
            for now in range(j * WINDOW + SAMPLE, end + 1, SAMPLE):
                s.simulationStep(now)
                car_delay += np.asarray(get_q(s, arm_by_vehicle)) * SAMPLE
                people_delay += (
                    sum(s.person.getWaitingTime(k) > 0 for k in s.person.getIDList()) * SAMPLE
                )
                removed += s.simulation.getStartingTeleportNumber()
            final = get_q(s, arm_by_vehicle)
            result.append(
                {
                    "key": episode["key"],
                    "origin": episode["origin"],
                    "window_index": j,
                    "method": tag,
                    "action": selected,
                    "initial_queue_sum": sum(initial),
                    "end_queue": sum(final),
                    "vehicle_wait_seconds": float(car_delay.sum()),
                    "pedestrian_wait_seconds": people_delay,
                    "sampled_teleport_starts": removed,
                    "planned_cars": episode["car_counts"][j],
                    "planned_people": episode["ped_counts"][j],
                    "known_car_arrivals_during_window": episode["car_counts"][j],
                    **dict(zip(Q, initial)),
                    **dict(zip(CH, actions[selected])),
                    **dict(zip(TARGETS, episode["forecast"][j])),
                    **{f"{a}_wait_seconds": float(wait) for a, wait in zip(ARMS, car_delay)},
                    **{f"{a}_end_queue": v for a, v in zip(ARMS, final)},
                }
            )
    finally:
        s.close()
    # SUMO logs every simulated time step; collision inspection is independent of queue sampling.
    lines = err.read_text(encoding="utf-8", errors="replace").splitlines() if err.is_file() else []
    if not lines and not retain_log:
        err.unlink(missing_ok=True)
    crash = [x for x in lines if any(k in x.lower() for k in ("collision", "collided"))]
    teleport = [x for x in lines if "teleport" in x.lower()]
    fatal = [x for x in lines if x.startswith("Error:")]
    if fatal:
        raise RuntimeError(f"{tag}: {fatal[:4]}")
    for row in result:
        row["episode_collision_warning_count"] = len(crash)
        row["episode_teleport_warning_count"] = len(teleport)
    return result


def audit_smoke(args):
    root = args.output.resolve()
    meta, _ = settings(root)
    e = next(
        (x for x in meta["episodes"] if min(x["car_counts"][:2]) > 0 and min(x["ped_counts"][:2]) > 0),
        meta["episodes"][0],
    )
    rows = run(root, e, "smoke", 2, lambda j, q: ANCHOR, retain_log=True)
    if any(r["episode_collision_warning_count"] or r["episode_teleport_warning_count"] for r in rows):
        raise RuntimeError("Smoke run reported a collision or teleport. Inspect the smoke log.")
    atomic_json(root / "smoke.json", rows)
    print(
        "Smoke:",
        [
            (
                r["vehicle_wait_seconds"],
                r["pedestrian_wait_seconds"],
                r["end_queue"],
                r["episode_collision_warning_count"],
            )
            for r in rows
        ],
    )


def training_one(root, e, index, selected):
    states = run(
        root,
        e,
        f"train_w{index}_a{selected}",
        index + 1,
        lambda j, q: selected if j == index else ANCHOR,
    )
    result = states[-1]
    result["sim_cost"] = result["vehicle_wait_seconds"] + END_WEIGHT * result["end_queue"]
    return result


def training_episode(root, episode, windows, count):
    from itertools import product

    decisions = product(windows, range(count))
    return [training_one(root, episode, window, action) for window, action in decisions]


def generate_training(args):
    root = args.output.resolve()
    j, _ = settings(root)
    episodes = [e for e in j["episodes"] if e["split"] == "train"]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = collect(
            workers,
            root,
            "training",
            episodes,
            training_episode,
            j["train_decisions_per_episode"],
            len(j["actions"]),
        )
    df = pd.DataFrame(rows).sort_values(["key", "window_index", "action"])
    for _, block in df.groupby(["key", "window_index"]):
        assert len(block) == len(j["actions"])
        assert (block[Q + TARGETS].nunique() == 1).all(), "Different initial queues among candidates"
    write_csv(df, root / "training_counterfactuals.csv", index=False)
    print(
        "Generated",
        len(df),
        "rows. Collision/teleport runs:",
        int((df.episode_collision_warning_count.gt(0) | df.episode_teleport_warning_count.gt(0)).sum()),
    )


def options():
    from ..models.knn_regression import build as knn
    from ..models.ridge_regression import build as linear
    from ..models.random_forest import build as rf
    from ..models.support_vector_regression import build as svr
    from ..models.xgboost_model import build as xgb

    return {"linear": linear(), "knn": knn(), "svr": svr(), "rf": rf(), "xgb": xgb()}


def transform(x, name):
    result = x[FEATURES].copy()
    if name == "linear":
        from ..models.ridge_regression import add_interactions

        add_interactions(result)
    return result


@lru_cache(maxsize=5)
def load_model(root, method):
    return joblib.load(root / "models" / f"{method}.joblib")["model"]


def validate_one(root, e, method):
    inputs, _ = settings(root)
    frozen = result_json(root / "fixed_selected.json")
    if method == "fixed":
        model = None
    else:
        model = load_model(root, method)

    def choose(j, q):
        if j == 0:
            return ANCHOR
        if model is None:
            return frozen["action"]
        q0 = pd.DataFrame([score(e["forecast"][j], q, a) for a in inputs["actions"]], columns=FEATURES)
        return int(np.argmin(model.predict(transform(q0, method))))

    rows = run(root, e, "may_" + method, 4, choose)
    return rows[1:]


def fixed_training_one(root, e, action):
    rows = run(root, e, f"fixed_train_a{action}", 4, lambda j, q: ANCHOR if j == 0 else action)[1:]
    return [
        {
            "key": e["key"],
            "action": action,
            "cost": sum(r["vehicle_wait_seconds"] + END_WEIGHT * r["end_queue"] for r in rows),
            "collision_warnings": rows[0]["episode_collision_warning_count"],
            "teleport_warnings": rows[0]["episode_teleport_warning_count"],
        }
    ]


def fixed_episode(root, e, count):
    return [row for action in range(count) for row in fixed_training_one(root, e, action)]


def validation_episode(root, e, methods):
    return [row for method in methods for row in validate_one(root, e, method)]


def fit_validate(args):
    root = args.output.resolve()
    training = pd.read_csv(root / "training_counterfactuals.csv")
    safe = training[
        (training.episode_collision_warning_count == 0) & (training.episode_teleport_warning_count == 0)
    ].copy()
    if len(safe) < 0.75 * len(training) or safe.action.nunique() < 9:
        raise RuntimeError(
            f"Too many unsafe scenarios for this pilot: {len(safe)}/{len(training)} usable branches"
        )
    directory = root / "models"
    directory.mkdir(exist_ok=True)
    scale = float(safe.sim_cost.std())
    mean = float(safe.sim_cost.mean())
    y = (safe.sim_cost.to_numpy() - mean) / scale
    for name, model in options().items():
        with threadpool_limits(1):
            model.fit(transform(safe, name), y)
        joblib.dump(
            {
                "model": model,
                "cost_std": scale,
                "cost_mean": mean,
                "features": FEATURES,
                "model_features": transform(safe, name).columns.tolist(),
            },
            directory / f"{name}.joblib",
        )
    inputs, _ = settings(root)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        fixed_results = collect(
            workers,
            root,
            "fixed_training",
            [e for e in inputs["episodes"] if e["split"] == "train"],
            fixed_episode,
            len(inputs["actions"]),
        )
        pool = pd.DataFrame(fixed_results).sort_values(["key", "action"])
        write_csv(pool, root / "training_fixed_rollouts.csv", index=False)
        by_action = pool.groupby("action").agg(
            cost=("cost", "sum"),
            collisions=("collision_warnings", "sum"),
            teleports=("teleport_warnings", "sum"),
        )
        qualified = by_action[(by_action.collisions == 0) & (by_action.teleports == 0)]
        if qualified.empty:
            raise RuntimeError("No fixed candidate passes training safety checks")
        fixed = int(qualified.cost.idxmin())
        save(
            root / "fixed_selected.json",
            {
                "action": fixed,
                "source": "Lowest total cost in continuous February through April rollouts among eligible fixed plans",
            },
        )
        print("Five candidates trained. Fixed action (training only):", fixed, flush=True)
        may = collect(
            workers,
            root,
            "may_validation",
            [e for e in inputs["episodes"] if e["split"] == "validation"],
            validation_episode,
            [*options(), "fixed"],
        )
    may = pd.DataFrame(may).sort_values(["key", "method", "window_index"])
    write_csv(may, root / "may_rollouts_15min.csv", index=False)
    agg = may.groupby("method").agg(
        scenarios=("key", "nunique"),
        windows=("window_index", "size"),
        planned_cars=("planned_cars", "sum"),
        planned_people=("planned_people", "sum"),
        car_wait=("vehicle_wait_seconds", "sum"),
        pedestrian_wait=("pedestrian_wait_seconds", "sum"),
        mean_end_queue=("end_queue", "mean"),
        collision_warnings=("episode_collision_warning_count", "max"),
        teleport_warnings=("episode_teleport_warning_count", "max"),
    )
    agg["wait_seconds_per_planned_car"] = agg.car_wait / agg.planned_cars
    agg["mean_queue_including_pending"] = agg.car_wait / (agg.windows * WINDOW)
    agg["wait_seconds_per_planned_person"] = agg.pedestrian_wait / agg.planned_people
    agg["selection_cost"] = agg.car_wait + END_WEIGHT * agg.mean_end_queue * agg.windows
    agg = agg.sort_values("selection_cost")
    write_csv(agg, root / "may_model_comparison.csv")
    allowed = agg.loc[
        (agg.index != "may_fixed") & (agg.collision_warnings == 0) & (agg.teleport_warnings == 0)
    ]
    if allowed.empty:
        raise RuntimeError("No candidate passes zero collision/teleport validation")
    choice = allowed.index[0]
    atomic_json(
        root / "may_selection.json",
        {
            "selected_model": choice,
            "fixed_action": fixed,
            "selection_metric": "Lowest May vehicle waiting exposure plus 60 vehicle-seconds per vehicle left queued at each window end, among safe learned models.",
            "june_used": False,
            "training_runs": len(training),
            "valid_training_runs": len(safe),
            "training_episodes": int(training.key.nunique()),
            "validation_episodes": int(may.key.nunique()),
            "scope": "B group only. No June evaluation.",
            "mean_wait": agg["wait_seconds_per_planned_car"].to_dict(),
        },
    )
    print(agg.round(3).to_string(), flush=True)
    print("Selected", choice, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "smoke", "training", "fit"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runtime", type=Path)
    p.add_argument("--traffic", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--train-per-month", type=int, default=4)
    p.add_argument("--val-episodes", type=int, default=5)
    p.add_argument(
        "--full",
        action="store_true",
        help="Use every eligible full hour; train on all post-warmup windows.",
    )
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    {"prepare": prepare, "smoke": audit_smoke, "training": generate_training, "fit": fit_validate}[
        a.stage
    ](a)


if __name__ == "__main__":
    main()
