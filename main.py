"""
Entry point for the predictive pipeline. Run from the project root:

    python main.py train --task classification    # or regression, or all
    python main.py predict                        # test.csv -> Kaggle submission + spend predictions
    python main.py client --input examples/new_customer.json

train:   load -> clean -> drop invalid training rows -> join clientes.csv -> engineered features
         -> set the latest purchases aside (holdout) -> temporal cross-validation on the rest
         -> fit on development, score on the holdout -> refit on every row -> save the model,
         one row on the runs table (results/runs_<task>.csv) + the full report in results/
predict: the saved models only (never retrains) -> results/submission.csv and
         results/regression_predictions.csv
client:  one new purchase (JSON) -> probability, decision and spend in the next 90 days
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data import load_config, load_data, output_dir
from src.evaluate import TemporalKFold, cross_validate_pipeline, cv_report, score_model
from src.inference import predict_purchases
from src.model import build_pipeline
from src.preprocessing import prepare_purchases, split_dev_holdout, split_features_target
from src.results import save_model, save_run, save_scores


def training_rows(task: str, df: pd.DataFrame, data_config: dict) -> pd.DataFrame:
    """
    Regression learns only from customers who returned and whose spend is known. A returning
    customer with no recorded spend has an unknown target, not a zero one.
    """
    if task == "classification":
        return df
    targets = data_config["targets"]
    known = (df[targets["classification"]] == 1) & df[targets["regression"]].notna()
    return df[known].reset_index(drop=True)


def train(task: str, config: dict) -> None:
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_config, task_config = config["data"], config[task]
    target, date = data_config["targets"][task], data_config["date_column"]
    selection_metric = task_config["selection_metric"]

    tables = load_data(data_config)
    df = prepare_purchases(tables["train"], tables["clientes"], config, training=True)
    df = training_rows(task, df, data_config)

    # the latest purchases are only used once, to score the final recipe
    dev, holdout = split_dev_holdout(df, date, config["holdout"]["fraction"], config["holdout"]["gap_days"])
    X_dev, y_dev, numeric, categorical = split_features_target(dev, data_config, target)
    X_holdout, y_holdout, _, _ = split_features_target(holdout, data_config, target)
    print(f"Task: {task}   |   model: {task_config['model']['type']}   |   selection metric: {selection_metric}")
    print(f"Data: {len(dev)} development rows   |   {len(holdout)} holdout rows (latest dates)")

    pipeline = build_pipeline(task, numeric, categorical, config)
    cv = TemporalKFold(date, config["cv"]["n_splits"], config["cv"]["gap_days"])
    fold_scores = cross_validate_pipeline(task, pipeline, X_dev, y_dev, cv, task_config)
    report = cv_report(fold_scores, "Temporal cross-validation (development set)")

    # the no-model floor on the same folds: what any real model has to beat
    floor_config = {**config, task: {**task_config, "model": {"type": "dummy"}}}
    floor_pipeline = build_pipeline(task, numeric, categorical, floor_config)
    floor = cross_validate_pipeline(task, floor_pipeline, X_dev, y_dev, cv, task_config)[selection_metric].mean()

    holdout_scores = score_model(task, pipeline.fit(X_dev, y_dev), X_holdout, y_holdout, task_config)
    report += "\nHoldout (fitted on development, scored on the latest purchases)\n"
    report += "\n".join(f"  {name:<18s} {value:.3f}" for name, value in holdout_scores.items()) + "\n"

    print(f"\n  {selection_metric}: {fold_scores[selection_metric].mean():.3f} "
          f"+/- {fold_scores[selection_metric].std(ddof=1):.3f}   no-model floor: {floor:.3f}")
    print("  Holdout: " + "   ".join(f"{k} {v:.3f}" for k, v in holdout_scores.items()))

    # the model we actually use: the same recipe, refit on every training row
    X_all, y_all, _, _ = split_features_target(df, data_config, target)
    final = build_pipeline(task, numeric, categorical, config).fit(X_all, y_all)
    bundle = {"pipeline": final, "features": [*numeric, *categorical],
              "threshold": config["classification"]["threshold"]}
    model_path = save_model(output_dir(config, "models_dir"), task, bundle)
    report += f"\nFinal model: {task_config['model']['type']} refit on all {len(df)} rows -> {model_path.name}\n"

    results_dir = output_dir(config, "results_dir")
    row = {"run": run, "model": task_config["model"]["type"], "params": str(task_config["model"].get("params")),
           "features": len(numeric) + len(categorical), "metric": selection_metric,
           "mean": fold_scores[selection_metric].mean(), "std": fold_scores[selection_metric].std(ddof=1),
           "floor": floor, **{f"holdout_{k}": v for k, v in holdout_scores.items()},
           **{f"fold_{i}": s for i, s in enumerate(fold_scores[selection_metric], start=1)}}
    runs = save_scores(results_dir / f"runs_{task}.csv", row)
    board = (runs.sort_values("mean", ascending=(task == "regression"))
             [["run", "model", "mean", "std", "floor", f"holdout_{selection_metric}"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    report += f"\nRuns table (best first):\n{board}\n"
    path = save_run(results_dir, run, task, config, report)
    print(f"\nRuns table (best first)\n{board}\n\nModel saved to {model_path}\nFull report: {path}\n")


def predict(config: dict) -> None:
    data_config = config["data"]
    tables = load_data(data_config)
    predictions = predict_purchases(tables["test"], tables["clientes"], config)

    id_column = data_config["id_column"]
    clf_target, reg_target = data_config["targets"]["classification"], data_config["targets"]["regression"]
    if not predictions[id_column].equals(tables["sample_submission"][id_column]):
        raise ValueError("Predicted IDs are not in the order of sample_submission.csv")

    results_dir = output_dir(config, "results_dir")
    predictions[[id_column, clf_target]].to_csv(results_dir / "submission.csv", index=False)
    returning = predictions[predictions[clf_target] == 1]
    returning[[id_column, clf_target, reg_target]].to_csv(results_dir / "regression_predictions.csv", index=False)
    print(f"{len(predictions)} purchases predicted, {len(returning)} expected to return.")
    print(f"Written to {results_dir}: submission.csv, regression_predictions.csv")


def client(input_path: Path, config: dict) -> None:
    """
    One purchase, given as a JSON with the columns of a test.csv row. Missing fields stay empty
    and are imputed by the pipeline (a new customer has no history).
    TODO: for a returning customer, compute the history fields from their purchases in train.csv.
    """
    data_config = config["data"]
    tables = load_data(data_config)
    template = tables["test"]
    with input_path.open(encoding="utf-8") as f:
        purchase = pd.DataFrame([json.load(f)]).reindex(columns=template.columns)
    numeric = template.select_dtypes("number").columns
    purchase[numeric] = purchase[numeric].apply(pd.to_numeric, errors="coerce")
    purchase[data_config["date_column"]] = pd.to_datetime(purchase[data_config["date_column"]])

    customer = data_config["customer_column"]
    known = purchase[customer].isin(tables["train"][customer]).iloc[0]
    result = predict_purchases(purchase, tables["clientes"], config).iloc[0]
    returns = bool(result[data_config["targets"]["classification"]])
    spend = result[data_config["targets"]["regression"]]

    print(f"Customer: {'returning' if known else 'new'}")
    print(f"Probability of buying again within 90 days: {result['probability']:.1%}")
    print(f"Decision: {'WILL RETURN' if returns else 'WILL NOT RETURN'}")
    print(f"Predicted spend in the next 90 days: {spend:.2f} EUR")
    print(f"Expected spend (probability x spend if they return): {result['expected_spend']:.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description="Repeat purchase and spend prediction.")
    parser.add_argument("--config", default=None, help="another config.yaml (default: the project's)")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train and save the models")
    train_parser.add_argument("--task", choices=["classification", "regression", "all"], default="all")
    commands.add_parser("predict", help="predict test.csv with the saved models")
    client_parser = commands.add_parser("client", help="predict one new purchase")
    client_parser.add_argument("--input", required=True, type=Path, help="JSON file with the purchase")
    args = parser.parse_args()
    config = load_config(args.config)

    if args.command == "train":
        for task in (["classification", "regression"] if args.task == "all" else [args.task]):
            train(task, config)
    elif args.command == "predict":
        predict(config)
    else:
        client(args.input, config)


if __name__ == "__main__":
    main()
