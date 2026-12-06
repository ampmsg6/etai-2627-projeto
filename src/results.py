"""Saves each run of main.py: one row per task on the scoreboard and the full report."""

from pathlib import Path

import pandas as pd


def save_scores(path: Path, row: dict) -> pd.DataFrame:
    """Adds one row to the scoreboard and returns all the rows."""
    runs = pd.read_csv(path, dtype={"run": str}) if path.is_file() else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(path, index=False)
    return runs


def save_run(results_dir: Path, run: str, config: dict, report_text: str) -> Path:
    """Writes the settings and the full report to results/run_<run>.txt."""
    models, prep = config["models"], config["preprocessing"]
    validation, tuning = config["validation"], config["tuning"]
    selection = config.get("feature_selection", {})

    tuning_line = (f"Optuna (TPE), {tuning['n_trials']} trials, nested CV with "
                   f"{tuning['n_inner_splits']} inner time folds" if tuning["enabled"] else "off")
    selection_line = (f"VoteSelector, min_votes={selection['min_votes']}" if selection.get("enabled") else "off")
    header = (
        f"Run: {run}\n"
        f"Classification model: {models['classification']['type']}  params={models['classification'].get('params')}\n"
        f"Regression model: {models['regression']['type']}  params={models['regression'].get('params')}  "
        f"target_transform={models['regression'].get('target_transform')}\n"
        f"Preprocessing: encoder={prep['encoder']}  scaler={prep['scaler']}  "
        f"numeric imputer={prep['imputation']['numeric_strategy']}  outliers={prep['outliers']['method']}\n"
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
