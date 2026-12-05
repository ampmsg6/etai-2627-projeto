"""
Saving each run of main.py, as in the course pipeline.

Printing to the terminal is gone once the window is closed, so every run also:
  - adds one row per task to the scoreboard (results/runs.csv): the model, its settings, the score
    on each validation fold, the dummy floor and the holdout, so all runs can be compared in one table,
    and any two of them fold by fold with corrected_paired_test() (src/evaluate.py);
  - writes the full report to results/run_<run>.txt.
The scoreboard is shared on GitHub; the reports stay local.
"""

from pathlib import Path

import pandas as pd


def save_scores(path: Path, row: dict) -> pd.DataFrame:
    """Appends one row to the scoreboard at path (created if needed) and returns all the rows."""
    runs = pd.read_csv(path, dtype={"run": str}) if path.is_file() else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(path, index=False)
    return runs


def save_run(results_dir: Path, run: str, config: dict, report_text: str) -> Path:
    """Writes the run's settings and full report to results_dir/run_<run>.txt and returns the path."""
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
