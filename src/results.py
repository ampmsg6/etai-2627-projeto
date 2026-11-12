"""Saving each run (its scores to the runs table, its report to disk) and the trained models."""
from pathlib import Path

import joblib
import pandas as pd


def save_scores(path: Path, row: dict) -> pd.DataFrame:
    """Appends one run to the CSV at `path` (created if needed) and returns all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if path.is_file() else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    runs.to_csv(path, index=False)
    return runs


def save_run(results_dir: Path, run: str, task: str, config: dict, report_text: str) -> Path:
    """Writes the run's settings and full report to results/run_<task>_<run>.txt."""
    task_config = config[task]
    header = (
        f"Run: {run}   Task: {task}\n"
        f"Model: {task_config['model']['type']}  params={task_config['model'].get('params')}\n"
        f"Preprocessing: {config['preprocessing']}\n"
        f"CV: {config['cv']['n_splits']} temporal folds, gap {config['cv']['gap_days']} days\n"
        f"Holdout: latest {config['holdout']['fraction']:.0%} of dates, gap {config['holdout']['gap_days']} days\n"
        f"Metrics: {task_config['metrics']}  selection metric: {task_config['selection_metric']}\n"
        + "=" * 60 + "\n\n"
    )
    path = results_dir / f"run_{task}_{run}.txt"
    path.write_text(header + report_text, encoding="utf-8")
    return path


def save_model(models_dir: Path, task: str, bundle: dict) -> Path:
    """The fitted pipeline plus what prediction needs (feature lists, threshold)."""
    path = models_dir / f"{task}.joblib"
    joblib.dump(bundle, path)
    return path


def load_model(models_dir: Path, task: str) -> dict:
    path = models_dir / f"{task}.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Train it first: python main.py train --task {task}")
    return joblib.load(path)
