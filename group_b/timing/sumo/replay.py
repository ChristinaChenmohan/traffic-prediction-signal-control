"""Train and validate signal timing policies with SUMO."""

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

from .allocations import CYCLE_SECONDS
from .pedestrians import PedestrianClearance
from .scene import (
    ARMS,
    TURNS,
    CH,
    WINDOW,
    action_grid,
    make_network,
    phases,
    save,
    spanning_data,
    make_demand,
    write_signal_programs,
)

STAMP = "origin_timestamp_utc"
TARGETS = [f"{a}_{t}" for a in ("east", "west", "south", "north") for t in TURNS]
Q = [f"queue_{arm}" for arm in ARMS]
FEATURES = TARGETS + Q + list(CH)
SAMPLE = 5
END_WEIGHT = 60
TRAIN_WINDOWS = (1, 3)


def read(p):
    x = pd.read_csv(p, index_col=0)
    x.index = pd.to_datetime(x.index, utc=True)
    return x


def result_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def prepare(args, *, select_episodes=None):
    root = args.output.resolve()
    spec = root / "pilot_inputs.json"
    if spec.exists():
        raise FileExistsError(spec)
    root.mkdir(parents=True, exist_ok=True)
    seg = root / "scene"
    m = make_network(seg, args.runtime)
    actions = action_grid(m)
    write_signal_programs(seg / "signal_programs.add.xml", m, actions)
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
        if select_episodes is not None:
            episodes.extend(select_episodes(blocks[month], forecast, month, args))
        else:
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
            "first_wave_reference": 0,
            "flexible_allocations": True,
            "time_resolution": WINDOW,
            "cycle_seconds": CYCLE_SECONDS,
            "pedestrian_yellow_seconds": m.get("pedestrian_yellow", 0),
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


def run(root, episode, tag, horizon, chooser, *, retain_log=False, measure_north_left=False):
    import libsumo as s

    inputs, map_ = settings(root)
    actions = inputs["actions"]
    compiled = [phases(map_, action) for action in actions]
    net = root / "scene/junction.net.xml"
    clearance = PedestrianClearance.from_network(net) if map_.get("pedestrian_yellow") else None
    route = root / "demand" / (episode["key"] + ".rou.xml")
    north_left_ids = set()
    if measure_north_left:
        from xml.etree import ElementTree

        north_left_ids = {
            vehicle.get("id") for vehicle in ElementTree.parse(route).getroot().iter("vehicle")
            if vehicle.get("route") == "north.left"
        }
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
            if isinstance(selected, tuple):
                action, allocation = -1, selected
                schedule = phases(map_, allocation)
                name = "adaptive"
            else:
                action, allocation = selected, actions[selected]
                schedule = compiled[selected]
                name = f"pilot_{selected}"
            plan = s.trafficlight.Logic(
                name, 0, 0, [s.trafficlight.Phase(t, code) for t, code in schedule]
            )
            s.trafficlight.setProgramLogic("J", plan)
            s.trafficlight.setProgram("J", name)
            s.trafficlight.setPhase("J", 0)
            s.trafficlight.setPhaseDuration("J", schedule[0][0])
            assert s.trafficlight.getRedYellowGreenState("J") == schedule[0][1]
            end = (j + 1) * WINDOW
            car_delay = np.zeros(4, dtype=float)
            people_delay = 0
            north_left_wait = 0
            north_left_queue = 0
            removed = 0
            for now in range(j * WINDOW + SAMPLE, end + 1, SAMPLE):
                if clearance:
                    clearance.advance(s, now)
                else:
                    s.simulationStep(now)
                car_delay += np.asarray(get_q(s, arm_by_vehicle)) * SAMPLE
                if measure_north_left:
                    north_left_queue = s.lane.getLastStepHaltingNumber("north_in_3")
                    north_left_queue += len(north_left_ids.intersection(s.simulation.getPendingVehicles()))
                    north_left_wait += north_left_queue * SAMPLE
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
                    "action": action,
                    "initial_queue_sum": sum(initial),
                    "end_queue": sum(final),
                    "vehicle_wait_seconds": float(car_delay.sum()),
                    "pedestrian_wait_seconds": people_delay,
                    "sampled_teleport_starts": removed,
                    "planned_cars": episode["car_counts"][j],
                    "planned_people": episode["ped_counts"][j],
                    "known_car_arrivals_during_window": episode["car_counts"][j],
                    **dict(zip(Q, initial)),
                    **dict(zip(CH, allocation)),
                    **dict(zip(TARGETS, episode["forecast"][j])),
                    **{f"{a}_wait_seconds": float(wait) for a, wait in zip(ARMS, car_delay)},
                    **{f"{a}_end_queue": v for a, v in zip(ARMS, final)},
                }
            )
            if measure_north_left:
                result[-1]["north_left_wait_seconds"] = north_left_wait
                result[-1]["north_left_end_queue"] = north_left_queue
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


def training_one(root, e, index, selected):
    anchor = settings(root)[0]["first_wave_reference"]
    states = run(
        root,
        e,
        f"train_w{index}_a{selected}",
        index + 1,
        lambda j, q: selected if j == index else anchor,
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


@lru_cache(maxsize=5)
def load_model(root, method):
    return joblib.load(root / "models" / f"{method}.joblib")["model"]

