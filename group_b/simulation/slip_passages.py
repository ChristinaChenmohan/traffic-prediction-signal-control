"""Register the official geofence map using the 12 geo-referenced zone polygons."""

import json
import hashlib
import pandas as pd
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares

ARMS = ["north", "east", "south", "west"]
GATES = [(470, 150, 224), (390, 188, 260), (330, 208, 259)]
# Pixel positions in a 1063 x 750 copy of sgn_grp_relation_zones.png.
ANCHORS = {
    "north_in": (590, 252),
    "north_out": (668, 287),
    "east_in": (723, 498),
    "east_out": (670, 600),
    "south_in": (471, 644),
    "south_out": (387, 612),
    "west_in": (333, 422),
    "west_out": (394, 311),
    "zebra_north": (593, 299),
    "zebra_east": (648, 514),
    "zebra_south": (425, 573),
    "zebra_west": (388, 396),
}


def load_map(repo):
    folder = repo / "data/raw/sitpet/layout"
    zones = {
        f["properties"]["name"]: np.array(f["geometry"]["coordinates"][0])
        for f in json.loads(
            (folder / "movement_relation_geofences.geojson").read_text()
        )["features"]
    }
    outline = np.array(
        json.loads((folder / "track_selection_polygon.geojson").read_text())[
            "features"
        ][0]["geometry"]["coordinates"][0]
    )
    im = Image.open(folder / "sgn_grp_relation_zones.png").convert("RGB")
    im.thumbnail((1100, 750))
    if im.size != (1063, 750):
        raise ValueError("Unexpected map edition")
    ar = np.array(im).astype(int)
    hulls = {}
    for name, mask in [
        ("in", (ar[:, :, 1] > 165) & (ar[:, :, 0] < 65) & (ar[:, :, 2] < 110)),
        ("out", (ar[:, :, 0] > 215) & (ar[:, :, 1] < 45) & (ar[:, :, 2] < 50)),
        ("zebra", (ar[:, :, 0] > 225) & (ar[:, :, 1] > 200) & (ar[:, :, 2] < 100)),
    ]:
        lab, _ = label(mask)
        for k in np.flatnonzero(np.bincount(lab.ravel()) > 1000):
            if k == 0:
                continue
            y, x = np.where(lab == k)
            if x.mean() > 820:
                continue
            p = np.column_stack((x, y))
            center = p.mean(axis=0)
            candidates = [
                a for a in ANCHORS if a.endswith("_" + name) or a.startswith(name + "_")
            ]
            a = min(candidates, key=lambda s: np.linalg.norm(center - ANCHORS[s]))
            if a in hulls:
                raise ValueError(a)
            hulls[a] = p[ConvexHull(p).vertices]
    if set(zones) != set(hulls):
        raise ValueError(f"Registration shapes: {hulls.keys()}")
    ref = np.array([13.0642, 47.8097])

    def coords(v):
        v = (v - ref) * 1e4
        return np.column_stack((v, np.ones(len(v))))

    controls = {k: v for k, v in zones.items() if not k.startswith("zebra_")}
    seed = np.linalg.lstsq(
        np.array([coords(v[:-1]).mean(axis=0) for v in controls.values()]),
        np.array([hulls[n].mean(axis=0) for n in controls]),
        rcond=None,
    )[0]
    # Align convex support lines, which are insensitive to text drawn inside polygons.
    dirs = np.array(
        [[np.cos(t), np.sin(t)] for t in np.linspace(0, 2 * np.pi, 60, endpoint=False)]
    ).T

    def residual(b):
        return np.concatenate(
            [
                np.max(coords(v) @ b.reshape(3, 2) @ dirs, axis=0)
                - np.max(hulls[k] @ dirs, axis=0)
                - 1
                for k, v in controls.items()
            ]
        )

    b = least_squares(residual, seed.flatten(), loss="soft_l1").x.reshape(3, 2)
    error = float(np.sqrt(np.mean(residual(b.ravel()) ** 2)))
    print(
        {
            k: round(float(np.sqrt(np.mean(v * v))), 2)
            for k, v in zip(controls, residual(b.ravel()).reshape(len(controls), -1))
        },
        flush=True,
    )
    if error > 1.5:
        raise ValueError(f"Registration RMS {error}")
    return zones, outline, im, ref, b, error


def topixels(x, y, ref, b):
    return (x - ref[0]) * 1e4 * b[0, 0] + (y - ref[1]) * 1e4 * b[1, 0] + b[2, 0], (
        x - ref[0]
    ) * 1e4 * b[0, 1] + (y - ref[1]) * 1e4 * b[1, 1] + b[2, 1]


BIG = np.iinfo(np.int64).max
COLUMNS = [
    "object_id",
    "timestamp_ms",
    "object_class",
    "tracking_status",
    "lat_deg",
    "lon_deg",
]


def contains(x, y, poly):
    inside = np.zeros(len(x), dtype=bool)
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (
                x < (x2 - x1) * (y - y1) / (y2 - y1) + x1
            )
    return inside


def full_objects(file):
    tail = pd.DataFrame()
    for batch in pd.read_csv(file, usecols=COLUMNS, chunksize=300000):
        joined = pd.concat((tail, batch), ignore_index=True)
        n = np.searchsorted(joined.object_id.to_numpy(), joined.object_id.iat[-1])
        if n:
            yield joined.iloc[:n]
        tail = joined.iloc[n:].copy()
    if not tail.empty:
        yield tail


def audit(file, repo, out):
    date = file.name[7:17]
    if not ("2025-01-01" <= date <= "2025-04-30"):
        raise ValueError(date)
    meta = json.loads(
        (repo / "data/processed/sitpet_v1_1/raw_tracks_index.json").read_text()
    )
    expected = next(m["sha256"] for m in meta if m["date_utc"] == date)
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Checksum mismatch")
    zones, outline, im, ref, b, rmse = load_map(repo)
    records = []
    counts = dict(raw_points=0, raw_ids=0, vehicle_ids=0, tracking_points=0)
    last_id = -1
    for block in full_objects(file):
        ids = block.object_id.to_numpy()
        if ids[0] <= last_id or np.any(ids[1:] < ids[:-1]):
            raise ValueError("Object ordering")
        last_id = ids[-1]
        counts["raw_points"] += len(block)
        counts["raw_ids"] += 1 + int(np.count_nonzero(np.diff(ids)))
        t = block.loc[block.tracking_status.eq("TRACKING")]
        if t.empty:
            continue
        ids = t.object_id.to_numpy()
        start = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        end = np.r_[start[1:], len(t)]
        veh = (
            np.add.reduceat(
                t.object_class.eq("vehicle").to_numpy(dtype=np.int64), start
            )
            > (end - start) / 2
        )
        counts["vehicle_ids"] += int(veh.sum())
        counts["tracking_points"] += len(t)
        lon = t.lon_deg.to_numpy()
        lat = t.lat_deg.to_numpy()
        ms = t.timestamp_ms.to_numpy()
        x, y = topixels(lon, lat, ref, b)
        first = {}
        last = {}
        for a in ARMS:
            for typ in ["in", "out"]:
                k = a + "_" + typ
                hit = contains(lon, lat, zones[k])
                first[k] = np.minimum.reduceat(np.where(hit, ms, BIG), start)
                last[k] = np.maximum.reduceat(np.where(hit, ms, -1), start)
        same = np.r_[False, ids[1:] == ids[:-1]]
        prevx = np.roll(x, 1)
        prevy = np.roll(y, 1)
        dt = ms - np.roll(ms, 1)
        if (same & (dt < 0)).any():
            raise ValueError("Time ordering")
        motion = (
            same
            & (dt > 0)
            & (dt <= 1000)
            & (prevx > x)
            & (np.hypot(x - prevx, y - prevy) < 120)
        )
        gatefirst = {}
        for pad in (-3, 0, 8):
            times = []
            for gx, lo, hi in GATES:
                cross = motion & (prevx >= gx) & (x < gx)
                ix = np.flatnonzero(cross)
                yi = prevy[ix] + (gx - prevx[ix]) / (x[ix] - prevx[ix]) * (
                    y[ix] - prevy[ix]
                )
                valid = ix[(yi >= lo - pad) & (yi <= hi + pad)]
                hits = np.full(len(ms), BIG)
                hits[valid] = ms[valid]
                times.append(np.minimum.reduceat(hits, start))
            gatefirst[pad] = np.stack(times, axis=1)
        gx, lo, hi = np.array(GATES[::-1]).T

        def corridor(margin):
            return (
                (x >= gx[0])
                & (x <= gx[-1])
                & (y >= np.interp(x, gx, lo) + margin)
                & (y <= np.interp(x, gx, hi) - margin)
            )

        inner = corridor(3)
        near = corridor(-8)
        near_obs = np.add.reduceat(near.astype("int64"), start)
        pub = contains(lon, lat, outline)
        pub_hit = np.logical_or.reduceat(pub, start)
        relevant = veh | (near_obs > 0) | (gatefirst[8] < BIG).any(axis=1)
        for i in np.flatnonzero(relevant):
            l, r = start[i], end[i]
            inhits = sorted(
                (int(first[a + "_in"][i]), a)
                for a in ARMS
                if first[a + "_in"][i] != BIG
            )
            outhits = sorted(
                (int(last[a + "_out"][i]), a) for a in ARMS if last[a + "_out"][i] >= 0
            )
            in_arm = inhits[0][1] if inhits else ""
            out_arm = outhits[-1][1] if outhits else ""
            g = gatefirst[0][i]
            seen = int((g < BIG).sum())

            def ordered(g):
                return bool(g[0] < g[1] < g[2] < BIG)

            # Independent short-track detector: continuous run inside the branch interior
            # with at least 60 px (~5.9 m) net westward displacement.
            dist = 0.0
            if near_obs[i]:
                inds = np.flatnonzero(inner[l:r]) + l
                if len(inds):
                    split = (
                        np.flatnonzero((np.diff(inds) > 1) | (np.diff(ms[inds]) > 1000))
                        + 1
                    )
                    for run in np.split(inds, split):
                        if len(run) > 1:
                            dist = max(
                                dist,
                                float(np.max(np.maximum.accumulate(x[run]) - x[run])),
                            )
            status = "outside"
            if near_obs[i] or seen:
                status = "near_only"
            if dist >= 60:
                status = "interior_passage"
            if ordered(g):
                a0 = l + np.searchsorted(ms[l:r], g[0])
                a1 = l + np.searchsorted(ms[l:r], g[2])
                if np.max(np.diff(ms[max(l, a0 - 1) : a1 + 1])) <= 1000:
                    status = "three_gates"
            track = dict(
                date=date,
                object_id=int(ids[l]),
                is_reference_vehicle=bool(veh[i]),
                dominant_class=(
                    str(t.object_class.iloc[l:r].value_counts().index[0])
                    if not veh[i]
                    else "vehicle"
                ),
                first_time=int(ms[l]),
                last_time=int(ms[r - 1]),
                first_in=in_arm,
                first_in_ms=inhits[0][0] if inhits else None,
                last_out=out_arm,
                last_out_ms=outhits[-1][0] if outhits else None,
                in_zones="|".join(a for _, a in inhits),
                out_zones="|".join(a for _, a in outhits),
                publication_polygon_tracking_hit=bool(pub_hit[i]),
                gates=seen,
                gates_strict=int((gatefirst[-3][i] < BIG).sum()),
                gates_wide=int((gatefirst[8][i] < BIG).sum()),
                wide_three=ordered(gatefirst[8][i]),
                near_points=int(near_obs[i]),
                interior_west_px=round(dist, 3),
                status=status,
            )
            records.append(track)
    out.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(records)
    df.to_csv(out / (date + "_ids.csv.gz"), index=False)
    (out / (date + "_meta.json")).write_text(
        json.dumps(dict(**counts, source_sha256=expected, registration_rms_px=rmse))
    )
    print(
        date,
        counts,
        df.status.value_counts().to_dict(),
        "wide",
        (df.gates_wide > 0).sum(),
        flush=True,
    )


def time(t):
    return (
        pd.Timestamp(int(t), unit="ms", tz="UTC").isoformat(timespec="milliseconds")
        if pd.notna(t)
        else ""
    )


def visit_bounds(x, y, t, a, b, up=715, down=235):
    # Extend towards the ends of the same westbound pass. Stop before a new approach.
    first = a
    eastmost = x[a]
    while first > 0:
        j = first - 1
        dt = (t[first] - t[j]) / 1000
        if (
            dt > 1
            or np.hypot(x[j] - x[first], y[j] - y[first]) > max(14, 330 * dt)
            or eastmost - x[j] > 25
        ):
            break
        first = j
        eastmost = max(eastmost, x[j])
        if x[j] >= up:
            break
    last = b
    westmost = x[b]
    while last + 1 < len(t):
        j = last + 1
        dt = (t[j] - t[last]) / 1000
        if (
            dt > 1
            or np.hypot(x[j] - x[last], y[j] - y[last]) > max(14, 330 * dt)
            or x[j] - westmost > 25
        ):
            break
        last = j
        westmost = min(westmost, x[j])
        if x[j] <= down:
            break
    return first, last


def collect_visits(repo, raw, src, date):
    df = pd.read_csv(src / (date + "_ids.csv.gz")).set_index("object_id")
    pick = df.index[
        df.status.isin(["three_gates", "interior_passage"])
        | (df.is_reference_vehicle & ((df.gates_wide > 0) | (df.near_points > 0)))
    ]
    zones, outline, im, ref, B, err = load_map(repo)
    path = raw / ("tracks_" + date + ".csv.gz")
    chunks = []
    for c in pd.read_csv(
        path,
        chunksize=500000,
        usecols=[
            "object_id",
            "timestamp_ms",
            "tracking_status",
            "object_class",
            "lon_deg",
            "lat_deg",
            "speed_ms",
        ],
    ):
        part = c.loc[c.object_id.isin(pick) & c.tracking_status.eq("TRACKING")]
        if len(part):
            chunks.append(part.copy())
    data = pd.concat(chunks)
    outrows = []
    segments = []
    maptrace = []
    for oid, g in data.groupby("object_id"):
        g = g.sort_values("timestamp_ms")
        t = g.timestamp_ms.to_numpy()
        xx = g.lon_deg.to_numpy()
        yy = g.lat_deg.to_numpy()
        x, y = topixels(xx, yy, ref, B)
        localclass = g.object_class.to_numpy()
        ixlist = []
        for gx, lo, hi in GATES:
            k = (
                np.flatnonzero(
                    (x[:-1] >= gx)
                    & (x[1:] < gx)
                    & (np.diff(t) <= 1000)
                    & (np.diff(t) > 0)
                    & (np.hypot(np.diff(x), np.diff(y)) < 120)
                )
                + 1
            )
            values = y[k - 1] + (gx - x[k - 1]) / (x[k] - x[k - 1]) * (y[k] - y[k - 1])
            ixlist.append(k[(values >= lo) & (values <= hi)])
        s = df.loc[oid]
        if s.status == "three_gates":
            a, b = int(ixlist[0][0]), int(ixlist[-1][0])
        else:
            gx, lo, hi = np.array(GATES[::-1]).T
            sel = (
                (x >= gx[0])
                & (x <= gx[-1])
                & (y >= np.interp(x, gx, lo) + 3)
                & (y <= np.interp(x, gx, hi) - 3)
            )
            idx = np.flatnonzero(sel)
            if s.status != "interior_passage" or len(idx) < 2:
                continue
            runs = np.split(
                idx, np.flatnonzero((np.diff(idx) > 1) | (np.diff(t[idx]) > 1000)) + 1
            )
            span = lambda q: np.max(np.maximum.accumulate(x[q]) - x[q])
            seq = max(runs, key=span)
            endpos = int(np.argmax(np.maximum.accumulate(x[seq]) - x[seq]))
            b = int(seq[endpos])
            a = int(seq[np.argmax(x[seq[: endpos + 1]])])
        first, last = visit_bounds(x, y, t, a, b)
        core_vote = float(np.mean(localclass[a : b + 1] == "vehicle"))
        whole = bool(s.is_reference_vehicle)

        def hits(l, r, kind):
            hh = []
            for arm in ARMS:
                key = arm + "_" + kind
                ix = np.flatnonzero(contains(xx[l : r + 1], yy[l : r + 1], zones[key]))
                if len(ix):
                    hh.append((t[l + ix[0]], arm))
            return "|".join(v for _, v in sorted(hh))

        main_first = s.first_in_ms
        relation = (
            "no_reference_vehicle"
            if not whole
            else "no_in_hit"
            if pd.isna(main_first)
            else (
                "before_pass"
                if main_first < t[first]
                else "after_pass"
                if main_first > t[last]
                else "during_pass"
            )
        )
        routeclass = "three_gates" if s.status == "three_gates" else "partial_interior"
        if core_vote <= 0.5:
            routeclass = "other_or_ambiguous_core"
        row = dict(
            date=date,
            object_id=int(oid),
            path_evidence=routeclass,
            stable_core_vehicle_fraction=round(core_vote, 4),
            whole_id_majority_vehicle=whole,
            core_median_speed_ms=round(float(g.speed_ms.iloc[a : b + 1].median()), 2),
            observed_gate_count=s.gates,
            narrow_gate_count=s.gates_strict,
            wide_gate_count=s.gates_wide,
            core_start_utc=time(t[a]),
            core_end_utc=time(t[b]),
            pass_start_utc=time(t[first]),
            pass_end_utc=time(t[last]),
            pass_in=hits(first, last, "in"),
            pass_out=hits(first, last, "out"),
            narrower_pass_in=hits(*visit_bounds(x, y, t, a, b, 680, 260), "in"),
            narrower_pass_out=hits(*visit_bounds(x, y, t, a, b, 680, 260), "out"),
            whole_id_ins=s.in_zones,
            whole_id_outs=s.out_zones,
            first_in=s.first_in,
            first_in_utc=time(main_first),
            last_out=s.last_out,
            last_out_utc=time(s.last_out_ms),
            first_in_relative_to_pass=relation,
            pass_hit_publication_polygon=bool(
                contains(xx[first : last + 1], yy[first : last + 1], outline).any()
            ),
            whole_id_hit_publication_polygon=bool(s.publication_polygon_tracking_hit),
        )
        outrows.append(row)
        if core_vote > 0.5:
            for i in range(first, last + 1):
                segments.append(
                    dict(
                        date=date,
                        object_id=int(oid),
                        timestamp_ms=t[i],
                        lon_deg=xx[i],
                        lat_deg=yy[i],
                        map_x=round(x[i], 3),
                        map_y=round(y[i], 3),
                        object_class=localclass[i],
                    )
                )
            # Preserve gaps and spatial discontinuities as breaks, including outside the actual slip pass.
            cuts = (
                np.flatnonzero(
                    (np.diff(t) > 1000)
                    | (
                        np.hypot(np.diff(x), np.diff(y))
                        > np.maximum(14, 330 * np.diff(t) / 1000)
                    )
                )
                + 1
            )
            maptrace.append(
                dict(
                    id=int(oid),
                    parts=[
                        np.round(np.column_stack((x[q], y[q])), 2).tolist()
                        for q in np.split(np.arange(len(t)), cuts)
                    ],
                )
            )
    pd.DataFrame(outrows).to_csv(src / (date + "_visits.csv"), index=False)
    pd.DataFrame(segments).to_csv(src / (date + "_segments.csv"), index=False)
    (src / (date + "_whole_paths.json")).write_text(json.dumps(maptrace))
    print(
        pd.DataFrame(outrows)
        .groupby(["path_evidence", "first_in_relative_to_pass"])
        .size(),
        flush=True,
    )
