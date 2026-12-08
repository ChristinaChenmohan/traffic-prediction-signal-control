"""Score frozen January-April candidates on May and select the best one."""

import json
import shutil

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from .data_and_metrics import (
    TARGETS,
    load_json,
    measures,
    output_parser,
    read_split,
    run_predict,
    save_json,
    sha256,
)


def validate(args):
    root = args.output.resolve()
    schema_path = root / "dataset" / "schema.json"
    manifest = load_json(root / "training_candidates.json")
    assert sha256(schema_path) == manifest["dataset_schema_sha256"]
    x, y = read_split(root, load_json(schema_path), "validation")
    assert pd.Timestamp(manifest["train_end"]) < x.index[0]
    actual = y.to_numpy()
    scores, winners = [], {}
    with threadpool_limits(limits=1), joblib.parallel_backend("threading"):
        for candidate in manifest["candidates"]:
            path = root / "training_candidates" / candidate["file"]
            assert sha256(path) == candidate["sha256"]
            bundle = joblib.load(path)
            name = candidate["model"]
            assert bundle["model"] == name and bundle["fit_split"] == "train"
            assert bundle["features"] == list(x) and bundle["targets"] == TARGETS
            mae = measures(actual, run_predict(bundle, x))["mae"]
            scores.append(
                {"model": name, "parameters": json.dumps(candidate["parameters"]), "may_mae": mae}
            )
            print(f"validation {name} {mae:.5f} {candidate['parameters']}", flush=True)
            if name not in winners or mae < winners[name]["may_mae"]:
                winners[name] = {
                    "model": name,
                    "may_mae": mae,
                    "parameters": candidate["parameters"],
                    "artifact_sha256": candidate["sha256"],
                    "path": path,
                }

    models = root / "models"
    models.mkdir()
    ranked = sorted(winners.values(), key=lambda row: row["may_mae"])
    for row in ranked:
        shutil.copy2(row.pop("path"), models / f"{row['model']}.joblib")
    pd.DataFrame(scores).to_csv(root / "may_trials.csv", index=False)
    pd.DataFrame(ranked).to_csv(root / "may_ranking.csv", index=False)
    selection = {
        key: value for key, value in manifest.items() if key not in {"candidates", "train_end"}
    }
    selection.update(
        {
            "selection": "Minimum May MAE, using models trained on January-April.",
            "selected_model": ranked[0]["model"],
            "ranked_models": ranked,
        }
    )
    save_json(root / "may_selection.json", selection)
    print(f"May selection frozen: {selection['selected_model']}", flush=True)


if __name__ == "__main__":
    validate(output_parser(__doc__).parse_args())
