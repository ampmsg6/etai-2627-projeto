"""Trains the final models on all of train.csv and saves them. Run with: python train.py"""

import argparse
import shutil
import tempfile

import joblib
import numpy as np

from src.data import PROJECT_ROOT, load_config, load_processed
from src.evaluate import tune_threshold
from src.preprocessing import split_features_target
from src.training import tuned_pipeline
from src.validation import get_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier", help="Classification model from models.options in config.yaml.")
    parser.add_argument("--regressor", help="Regression model from models.options in config.yaml.")
    parser.add_argument("--model-file", help="Override the saved model path.")
    args = parser.parse_args()
    config = load_config()
    np.random.seed(config["seed"])
    for task, name in [("classification", args.classifier), ("regression", args.regressor)]:
        if name is None:
            continue
        options = config["models"].get("options", {}).get(task, {})
        if name in options:
            config["models"][task] = options[name]
        elif name != config["models"][task]["type"]:
            parser.error(f"Unknown {task} model: {name}. Options: {list(options)}")
    if args.model_file:
        config["deployment"]["model_file"] = args.model_file
    train = load_processed(names=("train",), config=config)["train"]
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

    # the features each final model receives after the selection
    for task, model in [("classification", classifier), ("regression", regressor)]:
        if "select" in model.named_steps:
            names = model["preprocessing"].get_feature_names_out()
            if "anomaly" in model.named_steps:
                names = model["anomaly"].get_feature_names_out(names)
            names = model["select"].get_feature_names_out(names)
            kept = [name.split("__", 1)[-1] for name in names]
            print(f"\n{task}: {len(kept)} features kept (min_votes {model['select'].min_votes}): {', '.join(kept)}")
            
    # the cache folder is deleted, so the saved pipelines must not point to it
    classifier.set_params(memory=None)
    regressor.set_params(memory=None)
    shutil.rmtree(cache_dir, ignore_errors=True)

    path = PROJECT_ROOT / config["deployment"]["model_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": classifier, "threshold": threshold, "regressor": regressor, "config": config}, path)
    print(f"\nF1 threshold: {threshold:.3f}")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()