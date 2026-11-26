"""Metrics and evaluation for binary classification and regression."""

import numpy as np
import pandas as pd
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


def evaluate_model(model, X, y, task: str) -> dict:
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
    """Evaluate supplied positional folds, such as those from validation.get_splits.

    Pass the whole preprocessing/model pipeline so each fold refits both steps.
    Rows with missing targets are omitted within each fold. X and y must be aligned.
    """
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

def evaluate_holdout(model, X: pd.DataFrame, y, train_indices, valid_indices, task: str) -> dict:
    """Fit on the rows before the holdout and evaluate on the holdout."""
    y = pd.Series(y).reset_index(drop=True)

    # rows without a target are left out (for the regression: customers who did not return or who returned with no recorded spend)
    known_target = y.notna().to_numpy()
    train_indices = np.asarray(train_indices, dtype=int)
    valid_indices = np.asarray(valid_indices, dtype=int)
    train_indices = train_indices[known_target[train_indices]]
    valid_indices = valid_indices[known_target[valid_indices]]

    # clone so the model passed in is never changed
    fitted = clone(model).fit(X.iloc[train_indices], y.iloc[train_indices])
    evaluation = evaluate_model(fitted, X.iloc[valid_indices], y.iloc[valid_indices], task)
    evaluation["train_rows"] = len(train_indices)
    evaluation["validation_rows"] = len(valid_indices)
    return evaluation