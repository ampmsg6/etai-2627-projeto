"""Can the commercial team trust the predictions? Stability over time, calibration and spend intervals.

Every number here comes from out-of-sample predictions: in each period the final pipeline (same
hyperparameters) is refitted on the rows before it, as in the validation folds.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LogisticRegression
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

def expected_calibration_error(truth, scores, bins: int) -> float:
    """Mean gap between predicted probability and observed rate, weighted by the rows in each bin."""
    edges = np.quantile(scores, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, scores, side="right") - 1, 0, bins - 1)
    gaps = [abs(scores[which == b].mean() - truth[which == b].mean()) * (which == b).mean()
            for b in range(bins) if (which == b).any()]
    return float(np.sum(gaps))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibration(fitted: list, X: pd.DataFrame, y: pd.Series, bins: int) -> dict:
    """Reliability of the probabilities, before and after a sigmoid (Platt) recalibration.

    The recalibration of a period is learned only on the earlier periods, so it never sees the rows
    it corrects; the first fold has no earlier period and keeps its raw scores.
    """
    y = pd.Series(y).reset_index(drop=True)
    raw, recal, truth, names = [], [], [], []
    for k, p in enumerate(fitted):
        scores = positive_scores(p["model"], X.iloc[p["valid"]])
        labels = y.iloc[p["valid"]].to_numpy()
        if k == 0:
            adjusted = scores
        else:
            earlier_scores, earlier_labels = np.concatenate(raw), np.concatenate(truth)
            platt = LogisticRegression(C=1e6).fit(_logit(earlier_scores), earlier_labels)
            adjusted = platt.predict_proba(_logit(scores))[:, 1]
        raw.append(scores)
        recal.append(adjusted)
        truth.append(labels)
        names.append(p["period"])

    rows = []
    for name, s, r, t in zip(names, raw, recal, truth):
        rows.append({"period": name,
                     "Brier (raw)": brier_score_loss(t, s), "Brier (recalibrated)": brier_score_loss(t, r),
                     "ECE (raw)": expected_calibration_error(t, s, bins),
                     "ECE (recalibrated)": expected_calibration_error(t, r, bins),
                     "mean probability": s.mean(), "repeat rate": t.mean()})
    # the reliability curves use the periods with an earlier period, so both versions are on the same rows
    t, s, r = (np.concatenate(v[1:]) for v in (truth, raw, recal))
    return {"table": pd.DataFrame(rows).set_index("period"),
            "curve_raw": calibration_curve(t, s, n_bins=bins, strategy="quantile"),
            "curve_recalibrated": calibration_curve(t, r, n_bins=bins, strategy="quantile")}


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


def conformal_intervals(fitted: list, X: pd.DataFrame, y: pd.Series, coverage: float) -> dict:
    """Spend intervals scaled to reach the target coverage (normalised split conformal prediction).

    Works on log(1 + spend), so the interval stays positive and follows the skew of the spend.
    The trees' spread sigma(x) says where the forest is unsure. The signed scores (log error) / sigma(x)
    of the earlier periods give two factors, one per side, because the forest misses more often below
    than above; the interval of a new purchase is prediction x exp(q_low sigma(x)) to x exp(q_high sigma(x)).
    Like the recalibration, each period only uses the periods before it; the first fold has none.
    """
    y = pd.Series(y).reset_index(drop=True)
    history, rows, points = [], [], []
    for p in fitted:
        truth = y.iloc[p["valid"]].to_numpy()
        point = p["model"].predict(X.iloc[p["valid"]])
        sigma = np.log1p(np.clip(tree_predictions(p["model"], X.iloc[p["valid"]]), 0, None)).std(axis=1) + 1e-6
        log_point = np.log1p(np.clip(point, 0, None))
        log_error = np.log1p(truth) - log_point   # > 0: the real spend is above the prediction
        if history:
            scores = np.concatenate(history)
            # each side misses (1 - coverage) / 2; finite-sample levels of split conformal prediction
            n, tail = len(scores), (1 - coverage) / 2
            q_low = np.quantile(scores, max(0.0, np.floor((n + 1) * tail) / n))
            q_high = np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - tail)) / n))
            low = np.expm1(log_point + q_low * sigma)
            high = np.expm1(log_point + q_high * sigma)
            rows.append({"period": p["period"], "rows": len(truth), "q low": q_low, "q high": q_high,
                         "coverage": np.mean((truth >= low) & (truth <= high)),
                         "below interval": np.mean(truth < low), "above interval": np.mean(truth > high),
                         "median width": np.median(high - low)})
            points.append(pd.DataFrame({"period": p["period"], "truth": truth, "prediction": point,
                                        "low": low, "high": high}))
        history.append(log_error / sigma)
    return {"table": pd.DataFrame(rows).set_index("period"), "points": pd.concat(points, ignore_index=True)}
