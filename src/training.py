"""Builds and tunes the pipeline of one task, so main.py and train.py do it the same way."""

from src.models import build_pipeline
from src.tuning import tune_pipeline


def tuned_pipeline(config: dict, X, y, folds, task: str, memory=None):
    """Pipeline for the task, tuned on the validation folds when config.yaml has a search space."""
    pipeline = build_pipeline(config, X, task, memory=memory)
    tuning = config["tuning"]
    search_space = tuning["search_spaces"].get(task, {}).get(config["models"][task]["type"])
    if not (tuning["enabled"] and search_space):
        return pipeline, None

    metric = config["validation"]["selection_metric"][task]
    pipeline, study = tune_pipeline(pipeline, X, y, folds, task, metric, search_space,
                                    tuning["n_trials"], config["seed"],
                                    maximize=metric not in ("rmse", "mae"))
    print(f"\n{task}: best {metric} over {tuning['n_trials']} trials = {study.best_value:.3f}")
    print(f"best parameters: {study.best_params}")
    return pipeline, study