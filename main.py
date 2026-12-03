"""Trains and evaluates the models set in config.yaml. Run with: python main.py"""

import pandas as pd

from src.data import load_config, load_processed
from src.evaluate import cross_validate_model, evaluate_holdout, tune_threshold
from src.models import build_pipeline
from src.preprocessing import split_features_target
from src.tuning import tune_pipeline
from src.validation import get_splits


def main():
    config = load_config()
    train = load_processed()["train"]

    X, y_clf, y_reg = split_features_target(train, config)
    (holdout_train, holdout_valid), folds = get_splits(train[config["eda"]["date_column"]], config)

    for task, y in [("classification", y_clf), ("regression", y_reg)]:
        pipeline = build_pipeline(config, X, task)
        model_name = config["models"][task]["type"]

        # tuning: only where config.yaml has a search space for this task and model
        tuning = config["tuning"]
        search_space = tuning["search_spaces"].get(task, {}).get(model_name)
        if tuning["enabled"] and search_space:
            metric = config["validation"]["selection_metric"][task]
            pipeline, study = tune_pipeline(pipeline, X, y, folds, task, metric, search_space,
                                            tuning["n_trials"], config["seed"],
                                            maximize=metric not in ("rmse", "mae"))
            print(f"\n{task}: best {metric} over {tuning['n_trials']} trials = {study.best_value:.3f}")
            print(f"best parameters: {study.best_params}")

        floor = build_pipeline(config, X, task, config["models"]["floor"][task])

        # validation folds: used to compare models and pick the best one
        cv = cross_validate_model(pipeline, X, y, folds, task)
        cv_floor = cross_validate_model(floor, X, y, folds, task)

        # Kaggle scores F1, so the cut between 0 and 1 is chosen on the validation folds
        threshold = None
        if task == "classification":
            threshold = tune_threshold(pipeline, X, y, folds)
            print(f"\nF1 threshold chosen on the validation folds: {threshold:.3f}")

        # holdout: final check of the chosen model, never used to choose
        holdout = evaluate_holdout(pipeline, X, y, holdout_train, holdout_valid, task, threshold)
        holdout_floor = evaluate_holdout(floor, X, y, holdout_train, holdout_valid, task)

        print(f"\n{task}: {model_name} vs dummy floor")
        print("cross-validation (mean over the folds):")
        print(pd.DataFrame({model_name: cv["summary"]["mean"], "std": cv["summary"]["std"],
                            "floor": cv_floor["summary"]["mean"]}).round(3).to_string())
        print("holdout:")
        print(pd.DataFrame({model_name: holdout["metrics"], "floor": holdout_floor["metrics"]}).round(3).to_string())


if __name__ == "__main__":
    main()