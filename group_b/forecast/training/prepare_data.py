"""Build the chronological feature and target tables from the six monthly ZIPs."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .data_and_metrics import (
    EVIDENCE,
    HISTORY,
    INTERVAL_MS,
    LAGS,
    ORIGIN,
    SPLITS,
    STAMP,
    TARGETS,
    TURNS,
    ms,
    output_parser,
    save_json,
    sha256,
)


def package_data(args):
    source, root = args.data.resolve(), args.output.resolve()
    target = root / "dataset"
    if root.exists():
        raise FileExistsError(f"Choose a fresh experiment directory: {root}")
    target.mkdir(parents=True)
    if not (source / "2025-01.zip").is_file():
        raise FileNotFoundError(f"Expected the six monthly ZIPs in {source}")
    monthly, quality_rows, track_rows, calendars, hashes = [], [], [], [], {}
    required = [
        "object_id",
        "entry_arm",
        "turn",
        "first_in_ms",
        "track_end_ms",
        EVIDENCE,
        "repair_method",
    ]
    for month in (f"2025-{m:02d}" for m in range(1, 7)):
        archive = source / f"{month}.zip"
        hashes[archive.name] = sha256(archive)
        with ZipFile(archive) as bundle:
            with bundle.open("traffic_15min.csv.gz") as stream:
                flow = pd.read_csv(stream, compression="gzip", index_col=STAMP)[TARGETS]
            with bundle.open("quality_15min.csv.gz") as stream:
                quality = pd.read_csv(stream, compression="gzip", index_col=STAMP)
            with bundle.open("vehicle_turns.csv.gz") as stream:
                ledger = pd.read_csv(
                    stream,
                    compression="gzip",
                    usecols=required,
                    dtype={EVIDENCE: "Int64", "repair_method": object},
                )
            with bundle.open("calendar.csv.gz") as stream:
                calendars.append(pd.read_csv(stream, compression="gzip"))
        assert flow.index.equals(quality.index) and flow.notna().all(axis=1).equals(
            quality.occupied_cycle_proxy_ok
        )
        observed = quality[[x + "_observed" for x in TARGETS]].set_axis(TARGETS, axis=1)
        valid = quality.occupied_cycle_proxy_ok
        np.testing.assert_array_equal(observed.loc[valid], flow.loc[valid])
        monthly.append(observed)
        quality_rows.append(quality)
        known = ledger[ledger.turn.isin(TURNS)].copy()
        assert known.object_id.is_unique and known[EVIDENCE].notna().all()
        assert (known[EVIDENCE] >= known.track_end_ms + 200).all()
        track_rows.append(known)
        print(f"dataset {month}: {len(known):,} classified records", flush=True)

    observed = pd.concat(monthly)
    quality = pd.concat(quality_rows)
    index = pd.DatetimeIndex(pd.to_datetime(observed.index, utc=True), name=ORIGIN)
    times = ms(index)
    assert index.is_unique and np.all(np.diff(times) == INTERVAL_MS)
    q = quality.occupied_cycle_proxy_ok.to_numpy(dtype=bool)
    values = observed.to_numpy(dtype=np.int64)
    ledger = pd.concat(track_rows, ignore_index=True)
    assert ledger.object_id.is_unique
    movement = pd.Categorical(ledger.entry_arm + "_" + ledger.turn, categories=TARGETS).codes.astype(
        "int64"
    )
    assert (movement >= 0).all()
    first, available = ledger.first_in_ms.to_numpy(), ledger[EVIDENCE].to_numpy(dtype=np.int64)
    event_bin = (first - times[0]) // INTERVAL_MS
    assert (event_bin >= 0).all() and (event_bin < len(times)).all()
    keys = event_bin * len(TARGETS) + movement
    counts = np.bincount(keys, minlength=values.size).reshape(values.shape)
    np.testing.assert_array_equal(counts, values)
    latest_label = times + INTERVAL_MS
    np.maximum.at(latest_label, event_bin, available)
    x = []
    latency = {}
    for lag in LAGS:
        aligned = event_bin + lag
        ok = aligned < len(times)
        on_time = available[ok] <= times[aligned[ok]]
        encoded = (aligned[ok] * len(TARGETS) + movement[ok])[on_time]
        counts_asof = np.bincount(encoded, minlength=values.size).reshape(values.shape)
        assert np.all(counts_asof[lag:] <= values[:-lag])
        for i in np.linspace(lag, len(times) - 1, num=5, dtype=int):
            # Independent event-level check at five evenly spaced origins per lag.
            hit = (
                (first >= times[i] - lag * INTERVAL_MS)
                & (first < times[i] - (lag - 1) * INTERVAL_MS)
                & (available <= times[i])
            )
            np.testing.assert_array_equal(
                counts_asof[i], np.bincount(movement[hit], minlength=len(TARGETS))
            )
        x.append(counts_asof)
        latency[str(lag * 15)] = {
            "archive_classified_events": int(ok.sum()),
            "confirmed_by_origin": int(on_time.sum()),
        }

    local = index.tz_convert("Europe/Vienna")
    calendar = pd.concat(calendars, ignore_index=True)
    calendar.index = pd.to_datetime(calendar.pop(ORIGIN), utc=True)
    calendar = calendar.reindex(index)
    assert calendar.is_public_holiday.notna().all()
    assert (calendar.local_date.to_numpy() == local.strftime("%Y-%m-%d").to_numpy()).all()
    phase = (local.hour * 60 + local.minute) * (2 * np.pi / 1440)
    flags = {
        "is_weekend": local.dayofweek >= 5,
        "is_public_holiday": calendar.is_public_holiday,
        "time_of_day_sin": np.sin(phase),
        "time_of_day_cos": np.cos(phase),
    }
    flags.update({f"local_weekday_{j}": local.dayofweek == j for j in range(7)})
    X = pd.concat(
        [
            pd.DataFrame(np.column_stack(x), index=index, columns=HISTORY),
            pd.DataFrame(flags, index=index, dtype=float),
        ],
        axis=1,
    )
    y = pd.DataFrame(values, index=index, columns=TARGETS)
    eligible = pd.Series(q).rolling(5).sum().eq(5).to_numpy()
    schema = {
        "features": X.columns.tolist(),
        "targets": TARGETS,
        "standardize": HISTORY + ["time_of_day_sin", "time_of_day_cos"],
        "quality": "Original occupied-cycle proxy passes in the target window and four contiguous history windows. No turn-coverage threshold.",
        "time": "[t-60m,t-45m), [t-45m,t-30m), [t-30m,t-15m), [t-15m,t) predict [t,t+15m).",
        "target": "Classified main-junction turn counts (directly observed or explicitly repaired), attributed by first inlet time. Unknown and U-turn stay outside the 12 outputs.",
        "availability": "Historical event counted only when assumed availability timestamp (stable track end + 200 ms or confirmation if later) is at/before forecast origin.",
        "calendar": "Europe/Vienna, with holiday flags reused from the project's original calendar.",
        "source": str(source),
        "source_file_hashes": hashes,
        "north_source_classification_pct": float(
            100
            * observed[[f"north_{t}" for t in TURNS]].to_numpy().sum()
            / quality.north_inlet_events.sum()
        ),
        "latency_check": latency,
        "splits": {},
    }
    for name, (start, end) in SPLITS.items():
        in_split = (index.month >= start) & (index.month <= end)
        mask = eligible & in_split
        purged = 0
        if name != "test":
            boundary = pd.Timestamp(f"2025-{end+1:02d}-01", tz="UTC").value // 1_000_000
            leak = mask & (latest_label > boundary)
            purged = int(leak.sum())
            mask &= ~leak
        xx, yy = X.loc[mask, :], y.loc[mask, :]
        assert xx.index.equals(yy.index) and len(yy) > 0 and np.isfinite(xx.to_numpy()).all()
        xx.to_csv(target / f"X_{name}.csv.gz")
        yy.to_csv(target / f"y_{name}.csv.gz")
        north = yy[[x for x in TARGETS if x.startswith("north_")]].to_numpy().sum()
        inlet = quality.north_inlet_events.to_numpy()[mask].sum()
        schema["splits"][name] = {
            "rows": len(yy),
            "valid_target_windows": int((in_split & q).sum()),
            "purged_label_crossing_boundary": purged,
            "start_utc": yy.index[0].isoformat(),
            "end_utc": yy.index[-1].isoformat(),
            "north_classification_pct": float(100 * north / inlet),
            "late_night_00_05_local_rows": int((local.hour[mask] < 5).sum()),
            "X_sha256": sha256(target / f"X_{name}.csv.gz"),
            "y_sha256": sha256(target / f"y_{name}.csv.gz"),
        }
    save_json(target / "schema.json", schema)
    print(json.dumps(schema["splits"], indent=2), flush=True)


if __name__ == "__main__":
    parser = output_parser(__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Directory containing the six monthly ZIPs"
    )
    package_data(parser.parse_args())
