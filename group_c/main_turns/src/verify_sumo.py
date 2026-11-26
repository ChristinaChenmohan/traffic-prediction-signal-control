"""Audit the observed pilot signal program, movements and waits against the shared demand."""

from collections import Counter
import gzip
import json
import math
import statistics
import xml.etree.ElementTree as ET


def body_on_crossing(car, cross):
    (x0, y0), (x1, y1) = cross["endpoints"]
    axis = math.radians(float(car.get("angle")))
    ux, uy = math.sin(axis), math.cos(axis)
    cx = float(car.get("x")) - 2.5 * ux
    cy = float(car.get("y")) - 2.5 * uy
    dx = cx - (x0 + x1) / 2
    dy = cy - (y0 + y1) / 2
    hx = max(2.0, abs(x1 - x0) / 2)
    hy = max(2.0, abs(y1 - y0) / 2)
    return (
        abs(dx) < hx + 2.5 * abs(ux) + 0.9 * abs(uy)
        and abs(dy) < hy + 2.5 * abs(uy) + 0.9 * abs(ux)
        and abs(dx * ux + dy * uy) < 2.5 + hx * abs(ux) + hy * abs(uy)
        and abs(dx * uy - dy * ux) < 0.9 + hx * abs(uy) + hy * abs(ux)
    )


def measure(mode, pilot, scene, mapping, expected, base, *, strict_checks=True):
    out = pilot / mode
    actual = ET.parse(out / "tls.xml").findall("tlsState")
    if len(actual) != len(expected) or len(expected) != 3600:
        raise ValueError("TLS sample count")
    for t, (node, (idx, state)) in enumerate(zip(actual, expected)):
        if (
            float(node.get("time")),
            node.get("programID"),
            int(node.get("phase")),
            node.get("state"),
        ) != (t, mode, idx, state):
            raise ValueError(f"TLS mismatch {mode} {t}")
    states = [n.get("state") for n in actual]
    cars = {
        v.get("id"): (v.get("route").split("."), int(v.get("depart")))
        for v in ET.parse(pilot / "vehicles.rou.xml").findall("vehicle")
    }
    people = {
        p.get("id"): (p.find("walk").get("from").split("_")[0], int(p.get("depart")))
        for p in ET.parse(pilot / "people.rou.xml").findall("person")
    }
    moves = {
        (q["arm"], q["move"]): (i, q)
        for i, q in enumerate(mapping["links"])
        if q["kind"] == "car"
    }
    ped = {q["arm"]: i for i, q in enumerate(mapping["links"]) if q["kind"] == "ped"}
    # Read back the actual signals independently of the generated phase sequence.
    east_links = [i for (arm, _), (i, _) in moves.items() if arm == "east"]
    west_links = [i for (arm, _), (i, _) in moves.items() if arm == "west"]
    ew_overlap = sum(
        any(state[i] in "Ggy" for i in east_links) and any(state[i] in "Ggy" for i in west_links)
        for state in states
    )
    wrong_walk = sum(
        any(state[i] != ("G" if 74 <= second % 90 < 81 else "r") for i in ped.values())
        for second, state in enumerate(states)
    )
    if ew_overlap or wrong_walk:
        raise ValueError(f"Observed signal violation: EW overlap {ew_overlap}s, pedestrian timing {wrong_walk}s")
    crossing = {c["edge"]: a for a, c in mapping["crossings"].items()}
    via = {q["via"]: (q["arm"], q["move"]) for _, q in moves.values()}
    seen = {}
    last_in = {}
    entered = {}
    exited = {}
    seen_people = set()
    stopped = Counter()
    at_rounded_threshold = Counter()
    curb = {}
    walk = {}
    cleared = {}
    waiting_person_seconds = 0
    red_cars = []
    red_ped = []
    conflicts = []
    body_overlap = []
    nsteps = 0
    queues = []
    interval_only = 0
    with gzip.open(out / "trajectories.xml.gz", "rb") as f:
        for _, frame in ET.iterparse(f, events=["end"]):
            if frame.tag != "timestep":
                continue
            t = int(float(frame.get("time")))
            if t != nsteps:
                raise ValueError("Gap in FCD")
            nsteps += 1
            light = states[t]
            occupied = set()
            for p in frame.findall("person"):
                pid = p.get("id")
                arm, _ = people[pid]
                edge = p.get("edge")
                seen_people.add(pid)
                if edge.startswith(":J_w"):
                    curb.setdefault(pid, t)
                if edge in crossing:
                    if crossing[edge] != arm or pid not in curb:
                        raise ValueError("Wrong pedestrian trajectory")
                    if pid not in walk:
                        walk[pid] = t
                        if light[ped[arm]] != "G":
                            red_ped.append((pid, t))
                    occupied.add(arm)
                elif pid in walk:
                    cleared.setdefault(pid, t)
            for arm in occupied:
                if any(
                    light[i] in "Ggy"
                    for i, q in moves.values()
                    if arm in (q["arm"], q["out_arm"])
                ):
                    conflicts.append((t, arm))
            waiting_person_seconds += len(curb) - len(walk)
            queue = dict.fromkeys(mapping["incoming"], 0)
            for v in frame.findall("vehicle"):
                vid = v.get("id")
                route, dep = cars[vid]
                a, m = route
                idx, q = moves[a, m]
                seen.setdefault(vid, t)
                lane = v.get("lane")
                speed = float(v.get("speed"))
                # TripInfo counts completed movement steps, starting after insertion.
                if t > seen[vid] and speed <= 0.1:
                    stopped[vid] += 1
                    if speed == 0.1:
                        at_rounded_threshold[vid] += 1
                if lane.startswith(":J_"):
                    if lane in via and via[lane] != (a, m):
                        raise ValueError("Internal lane on wrong route")
                    if vid not in entered:
                        entered[vid] = t
                        if light[idx] == "r":
                            red_cars.append((vid, t))
                elif lane in mapping["incoming"][a]:
                    last_in[vid] = t
                    if speed <= 0.1:
                        queue[a] += 1
                elif lane == q["out_arm"] + "_out_1":
                    if vid not in exited:
                        exited[vid] = t
                        if vid not in entered:
                            interval_only += 1
                            if vid not in last_in or not any(
                                states[s][idx] in "Ggy"
                                for s in range(last_in[vid], t + 1)
                            ):
                                red_cars.append((vid, t))
                else:
                    raise ValueError(f"Vehicle {vid} on unexpected lane {lane}")
                for arm in occupied:
                    if body_on_crossing(v, mapping["crossings"][arm]):
                        body_overlap.append((t, vid, arm))
            queues.append(dict(second=t, **queue))
            frame.clear()
    if nsteps != 3600 or seen_people != set(people):
        raise ValueError("Missing FCD data")
    trips = ET.parse(out / "trips.xml")
    vehicle = {
        v.get("id"): v for v in trips.findall("tripinfo") if float(v.get("depart")) >= 0
    }
    if seen != {vid: int(float(v.get("depart"))) for vid, v in vehicle.items()}:
        raise ValueError("Departure cross-check")
    person_trip = {p.get("id"): p.find("walk") for p in trips.findall("personinfo")}
    if set(person_trip) != set(people):
        raise ValueError("Person trip mismatch")
    delays = []
    events = []
    stopped_diff = 0
    unexplained_wait = []
    for vid, ((a, m), dep) in cars.items():
        trip = vehicle.get(vid)
        idx, q = moves[a, m]
        inserted = seen.get(vid, 3600) - dep
        stop = float(trip.get("waitingTime")) if trip is not None else 0
        finished = trip is not None and float(trip.get("arrival")) >= 0
        if finished and (
            vid not in exited or trip.get("arrivalLane") != q["out_arm"] + "_out_1"
        ):
            raise ValueError("Completed trip lacks expected exit")
        stopped_diff += abs(stop - stopped[vid])
        if not stopped[vid] - at_rounded_threshold[vid] <= stop <= stopped[vid]:
            unexplained_wait.append(vid)
        delays.append(
            dict(
                id=vid,
                arm=a,
                move=m,
                out_arm=q["out_arm"],
                depart_requested=dep,
                depart_observed=seen.get(vid),
                first_internal=entered.get(vid),
                first_out=exited.get(vid),
                arrived=int(finished),
                insertion_s=inserted,
                trip_stop_s=stop,
                fcd_stop_s=stopped[vid],
                total_wait_s=inserted + stop,
            )
        )
    for pid, (a, dep) in people.items():
        wait = (walk.get(pid, 3600) - curb[pid]) if pid in curb else 0
        if wait < 0 or (
            float(person_trip[pid].get("arrival")) >= 0 and pid not in cleared
        ):
            raise ValueError("Pedestrian chronology")
        events.append(
            dict(
                id=pid,
                arm=a,
                depart_s=dep,
                curb_s=curb.get(pid),
                entry_s=walk.get(pid),
                cleared_s=cleared.get(pid),
                curb_wait_s=wait,
                trip_walk_stopped_s=float(person_trip[pid].get("waitingTime")),
            )
        )
    if sum(e["curb_wait_s"] for e in events) != waiting_person_seconds:
        raise ValueError("Pedestrian waiting-area integral mismatch")
    collision = ET.parse(out / "collisions.xml").findall("collision")
    checks = dict(
        ew_simultaneous_release_seconds=ew_overlap,
        pedestrian_signal_mismatch_seconds=wrong_walk,
        red_car_entries=red_cars,
        red_ped_entries=red_ped,
        occupied_crossing_with_conflicting_release=conflicts,
        car_body_on_occupied_crossing=body_overlap,
        collisions=len(collision),
        FCD_absolute_stop_difference_s=stopped_diff,
        FCD_outside_rounding_bounds=unexplained_wait,
        waiting_area_person_seconds=waiting_person_seconds,
        pedestrian_event_wait_sum_s=sum(e["curb_wait_s"] for e in events),
    )
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    if unexplained_wait:
        raise ValueError(f"TripInfo waiting time outside FCD rounding bounds: {unexplained_wait[:5]}")
    if strict_checks and (
        red_cars
        or red_ped
        or conflicts
        or collision
        or body_overlap
        or stopped_diff > 2
    ):
        raise ValueError(
            f"{mode} safety/wait checks: "
            + str({k: (v[:5] if isinstance(v, list) else v) for k, v in checks.items()})
        )
    log = (out / "sumo.log").read_text(errors="replace")
    fatal_log = ["teleporting", "no connection"]
    if strict_checks:
        fatal_log += ["collision with", "jammed"]
    if any(w in log.lower() for w in fatal_log):
        raise ValueError(log[:1500])
    base.table(out / "vehicle_events.csv", delays)
    base.table(out / "pedestrian_events.csv", events)
    base.table(out / "queues.csv", queues)
    movement = []
    for (a, m), (_, q) in moves.items():
        sample = [v for v in delays if v["arm"] == a and v["move"] == m]
        movement.append(
            dict(
                arm=a,
                move=m,
                planned=len(sample),
                observed_out=sum(v["first_out"] is not None for v in sample),
                arrived=sum(v["arrived"] for v in sample),
                mean_wait_s=statistics.mean(v["total_wait_s"] for v in sample)
                if sample
                else None,
            )
        )
    base.table(out / "actual_turns.csv", movement)
    direction = []
    for a in mapping["incoming"]:
        waits = [v["total_wait_s"] for v in delays if v["arm"] == a]
        ped_waits = [e["curb_wait_s"] for e in events if e["arm"] == a]
        q = [v[a] for v in queues]
        direction.append(
            dict(
                arm=a,
                cars=len(waits),
                car_mean_wait_s=statistics.mean(waits),
                people=len(ped_waits),
                ped_mean_wait_s=statistics.mean(ped_waits),
                mean_queue=statistics.mean(q),
                p95_queue=sorted(q)[int(0.95 * len(q)) - 1],
            )
        )
    base.table(out / "directions.csv", direction)
    return dict(
        mode=mode,
        cars=len(cars),
        persons=len(people),
        cars_inserted=len(seen),
        cars_reached_exit=len(exited),
        cars_arrived=sum(v["arrived"] for v in delays),
        ped_cleared=len(cleared),
        ped_waiting=len(curb) - len(walk),
        car_wait_s=statistics.mean(v["total_wait_s"] for v in delays),
        ped_wait_s=statistics.mean(v["curb_wait_s"] for v in events),
        fcd_car_wait_s=statistics.mean(
            v["insertion_s"] + v["fcd_stop_s"] for v in delays
        ),
        checked_seconds=nsteps,
        ew_simultaneous_release_seconds=ew_overlap,
        pedestrian_signal_mismatch_seconds=wrong_walk,
        short_crossings_interval_checked=interval_only,
        car_red=len(red_cars),
        ped_red=len(red_ped),
        occupied_conflicts=len(conflicts),
        collisions=len(collision),
    )
