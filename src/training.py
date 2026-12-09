"""Builds and tunes the pipeline of one task, so main.py and train.py do it the same way."""

from src.models import build_pipeline
from src.tuning import nested_cross_validate, tune_pipeline


def search_space_for(config: dict, task: str) -> dict | None:
    """The model's search space, plus the selection's min_votes when it is tuned with the model (week 8 notebook)."""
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