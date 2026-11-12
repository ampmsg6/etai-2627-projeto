"""
Evaluation: temporal cross-validation (`TemporalKFold`), the metrics of each task and the
per-fold report.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
    mean_absolute_error, precision_score, r2_score, recall_score, roc_auc_score,
    root_mean_squared_error,
)


class TemporalKFold:
    """
    Expanding-window folds: every fold trains on the past and validates on the next block of
    dates. Training rows within `gap_days` of the validation block are left out, because their
    90-day target overlaps it. Dates are read from X[date_column], so it also works on subsets
    (e.g. the inner folds of tuning). Compatible with scikit-learn and Optuna.
    """

    def __init__(self, date_column: str, n_splits: int = 5, gap_days: int = 90):
        self.date_column = date_column
        self.n_splits = n_splits
        self.gap_days = gap_days

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        dates = pd.to_datetime(X[self.date_column]).to_numpy()
        order = np.argsort(dates, kind="stable")
        blocks = np.array_split(order, self.n_splits + 1)   # the first block is only ever trained on
        gap = np.timedelta64(self.gap_days, "D")
        for block in blocks[1:]:
            train = np.flatnonzero(dates < dates[block].min() - gap)
            if len(train):
                yield train, np.sort(block)


def classification_scores(y_true, proba, threshold: float, metrics: list) -> dict:
    pred = (proba >= threshold).astype(int)
    available = {
        "roc_auc": lambda: roc_auc_score(y_true, proba),
        "average_precision": lambda: average_precision_score(y_true, proba),
        "accuracy": lambda: accuracy_score(y_true, pred),
        "balanced_accuracy": lambda: balanced_accuracy_score(y_true, pred),
        "precision": lambda: precision_score(y_true, pred, zero_division=0),
        "recall": lambda: recall_score(y_true, pred),
        "f1": lambda: f1_score(y_true, pred),
    }
    return {name: available[name]() for name in metrics}


def regression_scores(y_true, pred, metrics: list) -> dict:
    available = {
        "rmse": lambda: root_mean_squared_error(y_true, pred),
        "mae": lambda: mean_absolute_error(y_true, pred),
        "r2": lambda: r2_score(y_true, pred),
    }
    return {name: available[name]() for name in metrics}


def score_model(task: str, model, X, y, task_config: dict) -> dict:
    """All the task's metrics for a fitted model on (X, y)."""
    if task == "classification":
        return classification_scores(y, model.predict_proba(X)[:, 1],
                                     task_config["threshold"], task_config["metrics"])
    return regression_scores(y, model.predict(X), task_config["metrics"])


def cross_validate_pipeline(task: str, pipeline, X, y, cv, task_config: dict) -> pd.DataFrame:
    """One row per fold: the pipeline is cloned and re-fitted on the training rows of each fold."""
    rows = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X), start=1):
        model = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        scores = score_model(task, model, X.iloc[val_idx], y.iloc[val_idx], task_config)
        rows.append({"fold": fold, "train_rows": len(train_idx), "validation_rows": len(val_idx), **scores})
    return pd.DataFrame(rows)


def cv_report(fold_scores: pd.DataFrame, title: str) -> str:
    """Per-fold table followed by mean and std of every metric."""
    metrics = fold_scores.drop(columns=["fold", "train_rows", "validation_rows"])
    summary = pd.DataFrame({"mean": metrics.mean(), "std": metrics.std(ddof=1)})
    fmt = lambda v: f"{v:.3f}"
    return (f"{title}\n{fold_scores.to_string(index=False, float_format=fmt)}\n\n"
            f"{summary.to_string(float_format=fmt)}\n")
