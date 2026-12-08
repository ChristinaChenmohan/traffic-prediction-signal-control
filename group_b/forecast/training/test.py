"""Evaluate the frozen May selection using the independent June test set."""

import json

import numpy as np
import pandas as pd

from .data_and_metrics import (
    ARMS,
    TARGETS,
    load_json,
    measures,
    output_parser,
    read_split,
    run_predict,
    save_json,
    sha256,
)


def evaluate_june(args):
    import joblib
    from threadpoolctl import threadpool_limits

    root = args.output.resolve()
    schema = load_json(root / "dataset/schema.json")
    frozen = load_json(root / "may_selection.json")
    assert sha256(root / "dataset/schema.json") == frozen["dataset_schema_sha256"]
    test, yj = read_split(root, schema, "test")
    actual = yj.to_numpy()
    mask = {
        "all": np.ones(len(yj), dtype=bool),
        "high_actual_volume": actual.sum(axis=1) >= frozen["training_volume_80th_percentile"],
        "peak_clock": np.asarray(
            yj.index.tz_convert("Europe/Vienna")
            .strftime("%H:%M")
            .isin(frozen["training_peak_clock_slots"])
        ),
    }
    assert all(values.any() for values in mask.values())
    forecasts, rows, ledgers = {}, [], []
    with threadpool_limits(limits=1), joblib.parallel_backend("threading"):
        for row in frozen["ranked_models"]:
            name = row["model"]
            file = root / "models" / f"{name}.joblib"
            assert sha256(file) == row["artifact_sha256"]
            bundle = joblib.load(file)
            assert (
                bundle["fit_split"] == "train"
                and bundle["features"] == list(test)
                and bundle["targets"] == TARGETS
            )
            pred = run_predict(bundle, test)
            forecasts[name] = pred
            for label, use in mask.items():
                a, p = actual[use], pred[use]

                def record(level, key, aa, pp):
                    rows.append(
                        {
                            "model": name,
                            "subset": label,
                            "level": level,
                            "target": key,
                            "windows": int(use.sum()),
                            **measures(aa, pp),
                        }
                    )

                record("movement_average", "all", a, p)
                for j, key in enumerate(TARGETS):
                    record("movement", key, a[:, j], p[:, j])
                for j, arm in enumerate(ARMS):
                    cols = slice(j * 3, (j + 1) * 3)
                    record("approach_total", arm, a[:, cols].sum(axis=1), p[:, cols].sum(axis=1))
            val = pd.DataFrame(pred, index=yj.index, columns=[m + "_prediction" for m in TARGETS])
            val.insert(0, "model", name)
            ledgers.append(pd.concat([val, yj.add_suffix("_actual")], axis=1))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(root / "june_metrics.csv", index=False)
    pd.concat(ledgers).to_csv(root / "june_predictions.csv.gz")
    readback = pd.read_csv(root / "june_predictions.csv.gz")
    assert len(readback) == len(yj) * len(forecasts) and not readback.isna().any().any()
    selected = frozen["selected_model"]
    all_models = metrics[(metrics.level == "movement_average") & (metrics.subset == "all")]
    main = all_models.set_index("model")["mae"]
    champion = forecasts[selected]
    baseline = forecasts["persistence"]
    day = yj.index.strftime("%Y-%m-%d")
    per_day = (
        pd.DataFrame(
            {
                "selected_mae": np.abs(champion - actual).mean(axis=1),
                "naive_mae": np.abs(baseline - actual).mean(axis=1),
            }
        )
        .groupby(day)
        .agg(["size", "mean"])
    )
    wins = int((per_day["selected_mae"]["mean"] < per_day["naive_mae"]["mean"]).sum())
    june = {
        "selected_model": selected,
        "june_mae": float(main[selected]),
        "persistence_june_mae": float(main["persistence"]),
        "improvement_pct_vs_persistence": float((1 - main[selected] / main["persistence"]) * 100),
        "june_mae_by_model": main.to_dict(),
        "days_beating_persistence": wins,
        "evaluation_days_utc": len(per_day),
        "test_rows": len(test),
        "selection_file_sha256": sha256(root / "may_selection.json"),
        "models_frozen_before_june": True,
        "movement_details": metrics[
            (metrics.model == selected) & (metrics.subset == "all") & (metrics.level == "movement")
        ].to_dict(orient="records"),
    }
    save_json(root / "june_report.json", june)
    print(json.dumps({k: v for k, v in june.items() if k != "movement_details"}, indent=2), flush=True)


if __name__ == "__main__":
    evaluate_june(output_parser(__doc__).parse_args())
