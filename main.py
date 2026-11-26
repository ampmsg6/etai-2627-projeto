"""Trains and evaluates the models set in config.yaml. Run with: python main.py"""

import pandas as pd

from src.data import load_config, load_processed
from src.evaluate import cross_validate_model, evaluate_holdout
from src.models import build_pipeline
from src.preprocessing import split_features_target
from src.validation import get_splits


def main():
    config = load_config()
    train = load_processed()["train"]

    X, y_clf, y_reg = split_features_target(train, config)
    (holdout_train, holdout_valid), folds = get_splits(train[config["eda"]["date_column"]], config)

    for task, y in [("classification", y_clf), ("regression", y_reg)]:
        pipeline = build_pipeline(config, X, task)
        model_name = config["models"][task]["type"]

        # validation folds: used to compare models and pick the best one
        cv = cross_validate_model(pipeline, X, y, folds, task)
        # holdout: final check of the chosen model, never used to choose
        holdout = evaluate_holdout(pipeline, X, y, holdout_train, holdout_valid, task)

        print(f"\n{task}: {model_name}")
        print("cross-validation (mean and std over the folds):")
        print(cv["summary"][["mean", "std"]].round(3).to_string())
        print("holdout:")
        print(pd.Series(holdout["metrics"]).round(3).to_string())


if __name__ == "__main__":
    main()