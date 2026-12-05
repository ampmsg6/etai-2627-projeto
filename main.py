"""Trains and evaluates the models set in config.yaml. Run with: python main.py"""

import shutil
import tempfile

import pandas as pd

from src.data import load_config, load_processed
from src.evaluate import cross_validate_model, evaluate_holdout, tune_threshold
from src.models import build_pipeline
from src.preprocessing import split_features_target
from src.training import nested_scores, tuned_pipeline
from src.validation import get_splits


def main():
    config = load_config()
    train = load_processed()["train"]

    X, y_clf, y_reg = split_features_target(train, config)
    (holdout_train, holdout_valid), folds = get_splits(train[config["eda"]["date_column"]], config)
    dates = train[config["eda"]["date_column"]]   # nested CV builds its inner time folds from the dates

    # fitted preprocessing and selection are cached, so tuning trials that only change the model reuse them
    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")

    for task, y in [("classification", y_clf), ("regression", y_reg)]:
        pipeline, _ = tuned_pipeline(config, X, y, folds, task, memory=cache_dir)
        model_name = config["models"][task]["type"]

        floor = build_pipeline(config, X, task, config["models"]["floor"][task])

        # validation folds: used to compare models and pick the best one
        # a tuned model is scored with nested CV: the folds that chose its hyperparameters would be optimistic
        nested = nested_scores(config, X, y, dates, folds, task, memory=cache_dir)
        if nested is None:
            cv = cross_validate_model(pipeline, X, y, folds, task)
        else:
            cv = {"summary": nested["summary"].drop(index="inner_best")}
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
        print(f"{'nested ' if nested is not None else ''}cross-validation (mean over the folds):")
        print(pd.DataFrame({model_name: cv["summary"]["mean"], "std": cv["summary"]["std"],
                            "floor": cv_floor["summary"]["mean"]}).round(3).to_string())
        if nested is not None:
            metric = config["validation"]["selection_metric"][task]
            print(f"optimism check on {metric}: the tuner believed {nested['summary'].loc['inner_best', 'mean']:.3f}, "
                  f"the outer folds gave {cv['summary'].loc[metric, 'mean']:.3f}")
            print("chosen in each outer fold:")
            print(nested["chosen"].round(3).to_string())
        print("holdout:")
        print(pd.DataFrame({model_name: holdout["metrics"], "floor": holdout_floor["metrics"]}).round(3).to_string())

    shutil.rmtree(cache_dir, ignore_errors=True)


if __name__ == "__main__":
    main()