"""
Compares algorithms on the same temporal folds, with default hyperparameters (tuning comes later).

    python -m experiments.compare_models --task classification
    python -m experiments.compare_models --task regression

Writes results/compare_<task>.csv.
"""
import argparse

import pandas as pd

from main import training_rows
from src.data import load_config, load_data, output_dir
from src.evaluate import TemporalKFold, cross_validate_pipeline
from src.model import build_pipeline
from src.preprocessing import prepare_purchases, split_dev_holdout, split_features_target

CANDIDATES = {
    "classification": ["dummy", "logistic_regression", "knn", "decision_tree", "random_forest",
                       "extra_trees", "hist_gradient_boosting", "xgboost", "mlp"],
    "regression": ["dummy", "ridge", "knn", "decision_tree", "random_forest",
                   "extra_trees", "hist_gradient_boosting", "xgboost", "mlp"],
}
# only what each model needs to run cleanly; everything else stays at its default
BASE_PARAMS = {
    "logistic_regression": {"max_iter": 2000},
    "mlp": {"max_iter": 1000, "early_stopping": True},
    "random_forest": {"n_jobs": -1},
    "extra_trees": {"n_jobs": -1},
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["classification", "regression"], required=True)
    task = parser.parse_args().task
    config = load_config()
    data_config, task_config = config["data"], config[task]
    date = data_config["date_column"]

    tables = load_data(data_config)
    df = training_rows(task, prepare_purchases(tables["train"], tables["clientes"], config, training=True), data_config)
    dev, _ = split_dev_holdout(df, date, config["holdout"]["fraction"], config["holdout"]["gap_days"])
    X, y, numeric, categorical = split_features_target(dev, data_config, data_config["targets"][task])
    cv = TemporalKFold(date, config["cv"]["n_splits"], config["cv"]["gap_days"])

    rows = []
    for model_type in CANDIDATES[task]:
        config[task] = {**task_config, "model": {"type": model_type, "params": BASE_PARAMS.get(model_type, {})}}
        pipeline = build_pipeline(task, numeric, categorical, config)
        folds = cross_validate_pipeline(task, pipeline, X, y, cv, task_config)
        metrics = folds[task_config["metrics"]]
        rows.append({"model": model_type,
                     **{f"{m}_mean": v for m, v in metrics.mean().items()},
                     **{f"{m}_std": v for m, v in metrics.std(ddof=1).items()}})
        print(f"  {model_type:<24s} done", flush=True)

    key = f"{task_config['selection_metric']}_mean"
    table = pd.DataFrame(rows).sort_values(key, ascending=(task == "regression"))
    path = output_dir(config, "results_dir") / f"compare_{task}.csv"
    table.to_csv(path, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
