"""Can the commercial team trust the predictions? Stability over time, calibration and spend intervals.

Every number here comes from out-of-sample predictions: in each period the final pipeline (same
hyperparameters) is refitted on the rows before it, as in the validation folds.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import brier_score_loss

from src.evaluate import classification_metrics, positive_scores, regression_metrics


def periods(dates: pd.Series, folds: list, holdout: tuple) -> list:
    """The validation folds and the holdout, each with its name and date range."""
    dates = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    out = []
    for name, (train, valid) in [*((f"fold {k}", f) for k, f in enumerate(folds, start=1)), ("holdout", holdout)]:
        span = dates.iloc[valid]
        out.append({"period": name, "train": np.asarray(train), "valid": np.asarray(valid),
                    "dates": f"{span.min():%Y-%m} to {span.max():%Y-%m}"})
    return out


def out_of_sample(model, X: pd.DataFrame, y: pd.Series, period_list: list) -> list:
    """Refits a copy of the model on each period's training rows and keeps it with its validation rows.
    Rows with an unknown target (regression: spend not recorded) are left out, as in the folds."""
    y = pd.Series(y).reset_index(drop=True)
    known = y.notna().to_numpy()
    fitted = []
    for p in period_list:
        train, valid = p["train"][known[p["train"]]], p["valid"][known[p["valid"]]]
        fitted.append({**p, "valid": valid, "model": clone(model).fit(X.iloc[train], y.iloc[train])})
    return fitted


# 1. stability over time

def classification_stability(fitted: list, X: pd.DataFrame, y: pd.Series, threshold: float) -> pd.DataFrame:
    """ROC-AUC, F1, precision and recall of each period, with the repeat rate the model faced."""
    y = pd.Series(y).reset_index(drop=True)
    rows = []
    for p in fitted:
        scores = positive_scores(p["model"], X.iloc[p["valid"]])
        truth = y.iloc[p["valid"]]
        metrics = classification_metrics(truth, (scores >= threshold).astype(int), scores)
        rows.append({"period": p["period"], "dates": p["dates"], "rows": len(truth),
                     "repeat rate": truth.mean(), "predicted to return": (scores >= threshold).mean(),
                     **{k: metrics[k] for k in ("roc_auc", "f1", "precision", "recall")}})
    return pd.DataFrame(rows).set_index("period")


def regression_stability(fitted: list, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """RMSE, MAE and R² of each period, with the spend level and its largest value."""
    y = pd.Series(y).reset_index(drop=True)
    rows = []
    for p in fitted:
        truth = y.iloc[p["valid"]]
        rows.append({"period": p["period"], "dates": p["dates"], "rows": len(truth),
                     "mean spend": truth.mean(), "max spend": truth.max(),
                     **regression_metrics(truth, p["model"].predict(X.iloc[p["valid"]]))})
    return pd.DataFrame(rows).set_index("period")


# 2. calibration of the probabilities

def calibration(fitted: list, X: pd.DataFrame, y: pd.Series, bins: int) -> dict:
    """Brier score of each period and the reliability curve of all periods together."""
    y = pd.Series(y).reset_index(drop=True)
    rows, all_scores, all_truth = [], [], []
    for p in fitted:
        scores = positive_scores(p["model"], X.iloc[p["valid"]])
        truth = y.iloc[p["valid"]].to_numpy()
        rows.append({"period": p["period"], "Brier": brier_score_loss(truth, scores),
                     "mean probability": scores.mean(), "repeat rate": truth.mean()})
        all_scores.append(scores)
        all_truth.append(truth)
    curve = calibration_curve(np.concatenate(all_truth), np.concatenate(all_scores), n_bins=bins, strategy="quantile")
    return {"table": pd.DataFrame(rows).set_index("period"), "curve": curve}


# 3. uncertainty of the spend

def tree_predictions(pipeline, X: pd.DataFrame) -> np.ndarray:
    """Spend predicted by each tree of the forest, in euros (rows x trees)."""
    model = pipeline[-1]
    forest = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    if not hasattr(forest, "estimators_"):
        raise ValueError("Spend intervals need a forest (random_forest) as the final regressor.")
    features = pipeline[:-1].transform(X)
    per_tree = np.column_stack([tree.predict(features) for tree in forest.estimators_])
    return model.inverse_func(per_tree) if isinstance(model, TransformedTargetRegressor) else per_tree


def spend_intervals(fitted: list, X: pd.DataFrame, y: pd.Series, lower: float, upper: float) -> dict:
    """Interval between two quantiles of the trees' predictions, and how often the real spend falls inside.

    The trees disagree more where the forest is less sure, so a wider interval should go with a larger error.
    """
    y = pd.Series(y).reset_index(drop=True)
    rows, points = [], []
    for p in fitted:
        truth = y.iloc[p["valid"]].to_numpy()
        per_tree = tree_predictions(p["model"], X.iloc[p["valid"]])
        low, high = np.quantile(per_tree, [lower, upper], axis=1)
        point = p["model"].predict(X.iloc[p["valid"]])
        width, error = high - low, np.abs(truth - point)
        rows.append({"period": p["period"], "rows": len(truth),
                     "coverage": np.mean((truth >= low) & (truth <= high)),
                     "below interval": np.mean(truth < low), "above interval": np.mean(truth > high),
                     "median width": np.median(width),
                     "width vs |error| (Spearman)": pd.Series(width).corr(pd.Series(error), method="spearman")})
        points.append(pd.DataFrame({"period": p["period"], "truth": truth, "prediction": point,
                                    "low": low, "high": high}))
    return {"table": pd.DataFrame(rows).set_index("period"), "points": pd.concat(points, ignore_index=True)}
