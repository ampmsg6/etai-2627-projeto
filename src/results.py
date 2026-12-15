"""Saves each run of main.py: one row per task on the scoreboard and the full report."""

import csv
from pathlib import Path

import pandas as pd


def save_scores(path: Path, row: dict) -> pd.DataFrame:
    """Adds one row to the scoreboard and returns all the rows."""
    exists = path.is_file() and path.stat().st_size > 0
    columns = list(row)
    if exists:
        with path.open(newline="", encoding="utf-8") as file:
            columns = next(csv.reader(file))
        if set(row) != set(columns):
            raise ValueError("The scoreboard columns do not match the run fields.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerow({key: "" if pd.isna(value) else value for key, value in row.items()})
    return pd.read_csv(path, dtype={"run": str})


def save_run(results_dir: Path, run: str, config: dict, report_text: str,
             tasks=("classification", "regression")) -> Path:
    """Writes the settings and the full report to results/run_<run>.txt."""
    models, prep = config["models"], config["preprocessing"]
    validation, tuning = config["validation"], config["tuning"]
    selection = config.get("feature_selection", {})

    tuning_line = (f"Optuna (TPE), {tuning['n_trials']} trials, nested CV with "
                   f"{tuning['n_inner_splits']} inner time folds" if tuning["enabled"] else "off")
    selection_line = "off"
    if selection.get("enabled"):
        selection_line = ("VoteSelector, min_votes tuned (1-3)" if selection.get("tune_min_votes") and tuning["enabled"]
                          else f"VoteSelector, min_votes={selection['min_votes']}")
    model_lines = "".join(
        f"{task.capitalize()} model: {models[task]['type']}  params={models[task].get('params')}"
        + (f"  target_transform={models[task].get('target_transform')}" if task == "regression" else "")
        + "\n" for task in tasks
    )
    header = (
        f"Run: {run}\n"
        + model_lines
        + f"Preprocessing: encoder={prep['encoder']}  scaler={prep['scaler']}  "
        f"numeric imputer={prep['imputation']['numeric_strategy']}  outliers={prep['outliers']['method']}\n"
        f"anomaly score={prep.get('anomaly', {}).get('method', 'none')}\n"
        f"Validation: {validation['n_splits']} time folds of {validation['block_months']} months, "
        f"gap {validation['gap_days']} days, holdout {validation['holdout_months']} months  "
        f"selection metric: {validation['selection_metric']}\n"
        f"Feature selection: {selection_line}\n"
        f"Tuning: {tuning_line}\n"
        + "=" * 60 + "\n"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"run_{run}.txt"
    path.write_text(header + report_text, encoding="utf-8")
    return path
