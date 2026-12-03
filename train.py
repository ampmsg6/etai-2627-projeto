"""Trains the final models on all of train.csv and saves them. Run with: python train.py"""

import shutil
import tempfile

import joblib

from src.data import PROJECT_ROOT, load_config, load_processed
from src.evaluate import tune_threshold
from src.preprocessing import split_features_target
from src.training import tuned_pipeline
from src.validation import get_splits


def main():
    config = load_config()
    train = load_processed()["train"]
    X, y_clf, y_reg = split_features_target(train, config)
    _, folds = get_splits(train[config["eda"]["date_column"]], config)
    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")

    # classification: settings and threshold come from the validation folds, then one fit on every row
    classifier, _ = tuned_pipeline(config, X, y_clf, folds, "classification", memory=cache_dir)
    threshold = tune_threshold(classifier, X, y_clf, folds)
    classifier.fit(X, y_clf)

    # regression: learns only from customers who returned and whose spend is known
    regressor, _ = tuned_pipeline(config, X, y_reg, folds, "regression", memory=cache_dir)
    known = y_reg.notna()
    regressor.fit(X[known], y_reg[known])

    # the cache folder is deleted, so the saved pipelines must not point to it
    classifier.set_params(memory=None)
    regressor.set_params(memory=None)
    shutil.rmtree(cache_dir, ignore_errors=True)

    path = PROJECT_ROOT / config["deployment"]["model_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": classifier, "threshold": threshold, "regressor": regressor}, path)
    print(f"\nF1 threshold: {threshold:.3f}")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()