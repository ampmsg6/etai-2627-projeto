"""Hyperparameter tuning with Optuna, on the time-based validation folds."""

import optuna
from sklearn.base import clone
from src.evaluate import cross_validate_model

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