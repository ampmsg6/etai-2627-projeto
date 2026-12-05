"""Metrics and evaluation for binary classification and regression."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    """Binary metrics with class 1 as positive. AUC needs scores and both classes."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": np.nan,
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
    return metrics


def regression_metrics(y_true, y_pred) -> dict:
    """Errors in the target's original units, and R-squared."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred) if len(y_true) > 1 else np.nan,
    }


def positive_scores(model, X) -> np.ndarray:
    """Probability of class 1 for each row."""
    probabilities = model.predict_proba(X)
    positive_column = np.flatnonzero(np.asarray(model.classes_) == 1)
    return probabilities[:, positive_column[0]] if len(positive_column) else np.zeros(len(X))


def tune_threshold(model, X, y, folds) -> float:
    """Threshold with the best F1 on the validation folds. The holdout is not used."""
    y = pd.Series(y).reset_index(drop=True)
    scores, labels = [], []
    for train_indices, valid_indices in folds:
        fitted = clone(model).fit(X.iloc[train_indices], y.iloc[train_indices])
        scores.append(positive_scores(fitted, X.iloc[valid_indices]))
        labels.append(y.iloc[valid_indices])
    scores, labels = np.concatenate(scores), np.concatenate(labels)
    # every distinct score is a possible cut; keep the one with the highest F1
    candidates = np.unique(scores)
    f1 = [f1_score(labels, (scores >= t).astype(int), zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(f1))])


def evaluate_model(model, X, y, task: str, threshold: float | None = None) -> dict:
    """Evaluate a fitted model or pipeline on labelled rows."""
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'.")

    predictions = model.predict(X)
    if task == "regression":
        metrics = regression_metrics(y, predictions)
        return {"metrics": metrics, "report": pd.Series(metrics).to_string()}

    scores = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        positive_column = np.flatnonzero(np.asarray(model.classes_) == 1)
        if len(positive_column):
            scores = probabilities[:, positive_column[0]]
        else:
            scores = np.zeros(len(predictions))
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
    # with a tuned threshold, a row is 1 when its score reaches it (instead of 0.5)
    if threshold is not None and scores is not None:
        predictions = (scores >= threshold).astype(int)

    matrix = pd.DataFrame(
        confusion_matrix(y, predictions, labels=[0, 1]),
        index=pd.Index([0, 1], name="actual"),
        columns=pd.Index([0, 1], name="predicted"),
    )
    return {
        "metrics": classification_metrics(y, predictions, scores),
        "report": classification_report(y, predictions, labels=[0, 1], zero_division=0),
        "confusion_matrix": matrix,
    }


def cross_validate_model(model, X: pd.DataFrame, y, folds, task: str) -> dict:
    """Fits a fresh copy in each fold and scores it on that fold's validation rows."""
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'.")
    y = pd.Series(y).reset_index(drop=True)
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows.")

    known_target = y.notna().to_numpy()
    rows = []
    reports = {}
    for fold_number, (train_indices, valid_indices) in enumerate(folds, start=1):
        train_indices = np.asarray(train_indices, dtype=int)
        valid_indices = np.asarray(valid_indices, dtype=int)
        all_indices = np.concatenate((train_indices, valid_indices))
        if ((all_indices < 0) | (all_indices >= len(y))).any():
            raise ValueError(f"Fold {fold_number} contains indices outside X and y.")
        if np.intersect1d(train_indices, valid_indices).size:
            raise ValueError(f"Fold {fold_number} has rows in both training and validation.")

        train_indices = train_indices[known_target[train_indices]]
        valid_indices = valid_indices[known_target[valid_indices]]
        if len(train_indices) == 0 or len(valid_indices) == 0:
            raise ValueError(f"Fold {fold_number} has no labelled training or validation rows.")

        fold_model = clone(model)
        fold_model.fit(X.iloc[train_indices], y.iloc[train_indices])
        evaluation = evaluate_model(
            fold_model, X.iloc[valid_indices], y.iloc[valid_indices], task
        )
        rows.append({
            "fold": fold_number,
            "train_rows": len(train_indices),
            "validation_rows": len(valid_indices),
            **evaluation["metrics"],
        })
        reports[fold_number] = evaluation

    if not rows:
        raise ValueError("At least one fold is required.")

    fold_scores = pd.DataFrame(rows).set_index("fold")
    metrics = fold_scores.drop(columns=["train_rows", "validation_rows"])
    summary = metrics.agg(["mean", "std", "count"]).T
    return {"fold_scores": fold_scores, "summary": summary, "reports": reports}

def evaluate_holdout(model, X: pd.DataFrame, y, train_indices, valid_indices, task: str,
                     threshold: float | None = None) -> dict:
    """Fit on the rows before the holdout and evaluate on the holdout."""
    y = pd.Series(y).reset_index(drop=True)

    # regression: rows without a known spend are skipped
    known_target = y.notna().to_numpy()
    train_indices = np.asarray(train_indices, dtype=int)
    valid_indices = np.asarray(valid_indices, dtype=int)
    train_indices = train_indices[known_target[train_indices]]
    valid_indices = valid_indices[known_target[valid_indices]]

    fitted = clone(model).fit(X.iloc[train_indices], y.iloc[train_indices])
    evaluation = evaluate_model(fitted, X.iloc[valid_indices], y.iloc[valid_indices], task, threshold)
    evaluation["train_rows"] = len(train_indices)
    evaluation["validation_rows"] = len(valid_indices)
    return evaluation


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """Corrected paired t-test (Nadeau & Bengio): is A really better than B on the same folds?
    For rmse or mae, pass the scores with a minus sign. p_value below 0.05: the difference is real."""
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)   # A - B, fold by fold
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))   # corrected: the folds share training rows
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}


def cv_report(fold_scores: pd.DataFrame, title: str) -> str:
    """Per-fold table and mean ± std of every metric, as text for the run's report (course pipeline)."""
    metrics = fold_scores.drop(columns=["train_rows", "validation_rows"], errors="ignore")
    summary = pd.DataFrame({"mean": metrics.mean(), "std": metrics.std()})
    fmt = lambda v: f"{v:.3f}"
    return f"{title}\n{metrics.to_string(float_format=fmt)}\n\n{summary.to_string(float_format=fmt)}"
