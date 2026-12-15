"""Hyperparameter tuning with Optuna on the time-based folds, shared by main.py and train.py."""

import optuna
import pandas as pd
from sklearn.base import clone

from src.evaluate import cross_validate_model, evaluate_model, tune_threshold
from src.models import build_pipeline
from src.validation import time_splits

optuna.logging.set_verbosity(optuna.logging.WARNING)


def suggest_params(trial, search_space: dict) -> dict:
    """One value per hyperparameter, drawn from the ranges in config.yaml."""
    params = {}
    for name, spec in search_space.items():
        if spec["type"] == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown search-space type for {name}: {spec['type']}")
    return params


def tune_pipeline(pipeline, X, y, folds, task: str, metric: str, search_space: dict,
                  n_trials: int, seed: int, maximize: bool = True):
    """Tries n_trials combinations and keeps the one with the best mean score over the folds."""
    def objective(trial):
        params = suggest_params(trial, search_space)
        candidate = clone(pipeline).set_params(**params)
        scores = cross_validate_model(candidate, X, y, folds, task)["fold_scores"][metric]
        trial.set_user_attr("std", float(scores.std()))
        return scores.mean()

    direction = "maximize" if maximize else "minimize"
    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return clone(pipeline).set_params(**study.best_params), study


def nested_cross_validate(pipeline, X, y, dates, folds, task: str, metric: str, search_space: dict,
                          n_trials: int, seed: int, maximize: bool, n_inner_splits: int,
                          block_months: int, gap_days: int) -> dict:
    """
    Honest score of "tune, then refit" (notebook 04_hyperparameter_tuning): the inner folds choose, the outer fold judges.
    For each validation fold, the whole tuning runs again on the rows before it only (on inner time
    folds, with the same gap), the winner is refit on those rows and scored on the fold it never saw.
    The F1 threshold is a choice too, so it is also picked on the inner folds.
    """
    y = pd.Series(y).reset_index(drop=True)
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    rows, chosen = [], []
    for fold, (train_idx, valid_idx) in enumerate(folds, start=1):
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        inner = time_splits(dates.iloc[train_idx], n_inner_splits, block_months, gap_days)

        best, study = tune_pipeline(pipeline, X_train, y_train, inner, task, metric, search_space,
                                    n_trials, seed, maximize)
        threshold = tune_threshold(best, X_train, y_train, inner) if task == "classification" else None

        # regression: only rows with a known spend are used to fit and to score
        known = y_train.notna()
        best.fit(X_train[known], y_train[known])
        valid_idx = valid_idx[y.iloc[valid_idx].notna().to_numpy()]
        scores = evaluate_model(best, X.iloc[valid_idx], y.iloc[valid_idx], task, threshold)["metrics"]

        # inner_best: what the tuner believed; the outer score is what the winner really did
        rows.append({"fold": fold, "inner_best": study.best_value, **scores})
        chosen.append({"fold": fold, **study.best_params, **({"threshold": threshold} if threshold is not None else {})})

    fold_scores = pd.DataFrame(rows).set_index("fold")
    return {"fold_scores": fold_scores, "summary": fold_scores.agg(["mean", "std"]).T,
            "chosen": pd.DataFrame(chosen).set_index("fold")}


def tuning_report(study, nested: dict, metric: str, top: int = 5) -> str:
    """Best hyperparameters, top trials and the optimism check, as text for the run's report."""
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    trials = trials.rename(columns=lambda c: c.replace("params_model__", "").replace("user_attrs_", ""))
    trials = trials.rename(columns={"number": "trial", "value": f"mean {metric}"})
    best_first = trials.sort_values(f"mean {metric}", ascending=study.direction.name == "MINIMIZE")
    inner, outer = nested["summary"].loc["inner_best", "mean"], nested["summary"].loc[metric, "mean"]
    # optimism > 0: the tuner believed in a better score than the outer folds gave (lower is better for rmse/mae)
    optimism = (outer - inner) if study.direction.name == "MINIMIZE" else (inner - outer)
    return "\n".join([
        f"Tuning on the rows before the holdout ({len(study.trials)} Optuna trials, metric: {metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score: {study.best_value:.3f}  (best of all trials, optimistic, not reported)",
        "",
        f"Top {top} trials:",
        best_first.head(top).to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "Optimism check (nested CV):",
        f"  tuning score inside the outer folds (inner_best) mean = {inner:.3f}",
        f"  honest score on the outer folds mean               = {outer:.3f}",
        f"  optimism = {optimism:+.3f}   (the honest score is the one to report)",
    ])


def search_space_for(config: dict, task: str) -> dict | None:
    """The model's search space, plus the selection's min_votes when it is tuned with the model
    (notebook 08_feature_selection)."""
    space = config["tuning"]["search_spaces"].get(task, {}).get(config["models"][task]["type"])
    selection = config.get("feature_selection", {})
    if space and selection.get("enabled") and selection.get("tune_min_votes"):
        space = {**space, "select__min_votes": {"type": "int", "low": 1, "high": 3}}
    return space


def tuned_pipeline(config: dict, X, y, folds, task: str, memory=None):
    """Pipeline for the task, tuned on the validation folds when config.yaml has a search space."""
    pipeline = build_pipeline(config, X, task, memory=memory)
    tuning = config["tuning"]
    search_space = search_space_for(config, task)
    if not (tuning["enabled"] and search_space):
        return pipeline, None

    metric = config["validation"]["selection_metric"][task]
    pipeline, study = tune_pipeline(pipeline, X, y, folds, task, metric, search_space,
                                    tuning["n_trials"], config["seed"],
                                    maximize=metric not in ("rmse", "mae"))
    print(f"\n{task}: best {metric} over {tuning['n_trials']} trials = {study.best_value:.3f}")
    print(f"best parameters: {study.best_params}")
    return pipeline, study


def nested_scores(config: dict, X, y, dates, folds, task: str, memory=None):
    """Nested CV of the tuning: runs whenever the model is tuned; None when it isn't."""
    tuning, validation = config["tuning"], config["validation"]
    search_space = search_space_for(config, task)
    if not (tuning["enabled"] and search_space):
        return None

    metric = validation["selection_metric"][task]
    return nested_cross_validate(build_pipeline(config, X, task, memory=memory), X, y, dates, folds, task,
                                 metric, search_space, tuning["n_trials"], config["seed"],
                                 maximize=metric not in ("rmse", "mae"),
                                 n_inner_splits=tuning["n_inner_splits"],
                                 block_months=validation["block_months"], gap_days=validation["gap_days"])
