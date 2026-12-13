"""Trains and evaluates the models set in config.yaml. Run with: python main.py"""

import argparse
import hashlib
import shutil
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd

from src.data import PROJECT_ROOT, load_config, load_processed
from src.evaluate import cross_validate_model, cv_report, evaluate_holdout, tune_threshold
from src.models import build_pipeline
from src.preprocessing import split_features_target
from src.results import save_run, save_scores
from src.training import nested_scores, tuned_pipeline
from src.tuning import tuning_report
from src.validation import get_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("classification", "regression"))
    parser.add_argument("--model", help="Model from models.options in config.yaml; requires --task.")
    parser.add_argument("--holdout", action="store_true", help="Evaluate the reserved holdout for the final check.")
    args = parser.parse_args()
    config = load_config()
    np.random.seed(config["seed"])
    if args.model:
        if args.task is None:
            parser.error("--model requires --task.")
        options = config["models"].get("options", {}).get(args.task, {})
        if args.model in options:
            config["models"][args.task] = options[args.model]
        elif args.model != config["models"][args.task]["type"]:
            parser.error(f"Unknown {args.task} model: {args.model}. Options: {list(options)}")
    train = load_processed(names=("train",))["train"]

    X, y_clf, y_reg = split_features_target(train, config)
    (holdout_train, holdout_valid), folds = get_splits(train[config["eda"]["date_column"]], config)
    dates = train[config["eda"]["date_column"]]   # nested CV builds its inner time folds from the dates

    # fitted preprocessing and selection are cached, so tuning trials that only change the model reuse them
    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")

    # every run is saved (src/results.py)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    scoreboard = PROJECT_ROOT / config["output"]["scoreboard"]
    validation = config["validation"]
    # runs are only comparable on the same data and folds; the fingerprint changes when the cleaning does
    fingerprint = hashlib.md5(pd.util.hash_pandas_object(train, index=False).to_numpy().tobytes()).hexdigest()[:8]
    # the tuning is part of the setup too: a model tuned with fewer trials is not a fair comparison
    tuning, selection = config["tuning"], config.get("feature_selection", {})
    tuning_text = f"{tuning['n_trials']} trials" if tuning["enabled"] else "no tuning"
    if selection.get("enabled") and selection.get("tune_min_votes"):
        tuning_text += ", min_votes tuned"
    setup = (f"data {fingerprint} ({len(X)} rows), {validation['n_splits']} folds x {validation['block_months']} months, "
             f"gap {validation['gap_days']} days, holdout {validation['holdout_months']} months, {tuning_text}")
    report = []

    def show(text=""):
        """Prints a line and keeps it for the report."""
        print(text)
        report.append(str(text))

    tasks = {"classification": y_clf, "regression": y_reg}
    if args.task:
        tasks = {args.task: tasks[args.task]}
    for task, y in tasks.items():
        pipeline, study = tuned_pipeline(config, X, y, folds, task, memory=cache_dir)
        # the same model on log(1 + spend) is a different candidate, so it gets its own name
        model_name = config["models"][task]["type"]
        if config["models"][task].get("target_transform") == "log1p":
            model_name += "_log"
        metric = validation["selection_metric"][task]

        floor = build_pipeline(config, X, task, config["models"]["floor"][task])

        # validation folds: used to compare models and pick the best one
        # a tuned model is scored with nested CV: the folds that chose its hyperparameters would be optimistic
        nested = nested_scores(config, X, y, dates, folds, task, memory=cache_dir)
        if nested is None:
            cv = cross_validate_model(pipeline, X, y, folds, task)
            untuned = cv
        else:
            cv = {"summary": nested["summary"].drop(index="inner_best"), "fold_scores": nested["fold_scores"]}
            # the same model with the hyperparameters of config.yaml, to show what the tuning added
            untuned = cross_validate_model(build_pipeline(config, X, task, memory=cache_dir), X, y, folds, task)
        cv_floor = cross_validate_model(floor, X, y, folds, task)

        # full tables for the run's report, as in the course pipeline
        report.append(f"\n{'=' * 60}\n{task}: {model_name}\n{'=' * 60}")
        report.append(f"Hyperparameters from config.yaml: {config['models'][task].get('params')}\n")
        report.append(cv_report(untuned["fold_scores"], "Cross-validation (not tuned)"))
        report.append(f"\nNo-model floor (dummy, same folds): {metric} = {cv_floor['summary'].loc[metric, 'mean']:.3f}")
        if nested is not None:
            report.append("\n" + cv_report(nested["fold_scores"].drop(columns="inner_best"),
                                           "Nested cross-validation (tuned model, honest estimate)"))
            report.append("\nChosen in each outer fold:\n" + nested["chosen"].round(3).to_string())
            report.append("\n" + tuning_report(study, nested, metric))
        # Kaggle scores F1, so the cut between 0 and 1 is chosen on the validation folds
        threshold = None
        if task == "classification":
            threshold = tune_threshold(pipeline, X, y, folds)
            show(f"\nF1 threshold chosen on the validation folds: {threshold:.3f}")

        # holdout: final check of the chosen model, never used to choose
        holdout = holdout_floor = None
        if args.holdout:
            holdout = evaluate_holdout(pipeline, X, y, holdout_train, holdout_valid, task, threshold)
            holdout_floor = evaluate_holdout(floor, X, y, holdout_train, holdout_valid, task)

        # the terminal gets a summary; the per-fold tables are in the report
        print(f"\n{task}: {model_name} vs dummy floor")
        print(f"{'nested ' if nested is not None else ''}cross-validation (mean over the folds):")
        print(pd.DataFrame({model_name: cv["summary"]["mean"], "std": cv["summary"]["std"],
                            "untuned": untuned["summary"]["mean"], "floor": cv_floor["summary"]["mean"]}).round(3).to_string())
        if nested is not None:
            print(f"optimism check on {metric}: the tuner believed {nested['summary'].loc['inner_best', 'mean']:.3f}, "
                  f"the outer folds gave {cv['summary'].loc[metric, 'mean']:.3f}")
        if holdout is not None:
            show("\nholdout:")
            show(pd.DataFrame({model_name: holdout["metrics"], "floor": holdout_floor["metrics"]}).round(3).to_string())
            if task == "classification":
                report.append(f"\nHoldout classification report:\n{holdout['report']}\n{holdout['confusion_matrix'].to_string()}")

        # one row on the scoreboard, with the score of each fold
        fold_scores = cv["fold_scores"][metric]
        known = y.notna().to_numpy()   # regression: rows with a known spend
        prep = config["preprocessing"]
        save_scores(scoreboard, {
            "run": run, "task": task, "setup": setup, "model": model_name, "tuned": study is not None,
            "encoder": prep["encoder"], "scaler": prep["scaler"],
            "imputer": prep["imputation"]["numeric_strategy"], "outliers": prep["outliers"]["method"] + (f", anomaly {prep['anomaly']['method']}"
                                                        if prep.get("anomaly", {}).get("method", "none") != "none" else ""),
            # the min_votes the pipeline ended up with (tuned, or the config value)
            "feature_selection": (f"min_votes {pipeline.get_params()['select__min_votes']}"
                                  if "select" in pipeline.named_steps else "off"),
            "params": str(config["models"][task].get("params")),
            "tuned_params": str(study.best_params) if study is not None else "",
            "metric": metric, "mean": fold_scores.mean(), "std": fold_scores.std(),
            "untuned": untuned["summary"].loc[metric, "mean"],
            "floor": cv_floor["summary"].loc[metric, "mean"],
            **{f"fold_{fold}": score for fold, score in fold_scores.items()},
            "holdout": holdout["metrics"][metric] if holdout is not None else np.nan,
            # used by corrected_paired_test
            "test_train_ratio": float(np.mean([known[v].sum() / known[t].sum() for t, v in folds])),
        })

    shutil.rmtree(cache_dir, ignore_errors=True)

    # the runs on the same data and folds, best first
    runs = pd.read_csv(scoreboard, dtype={"run": str})
    for task in tasks:
        same = runs[(runs["task"] == task) & (runs["setup"] == setup)]
        best_first = same.sort_values("mean", ascending=same["metric"].iloc[0] in ("rmse", "mae"))
        show(f"\nscoreboard, {task} ({same['metric'].iloc[0]}), best first:")
        columns = ["run", "model", "tuned", "imputer", "feature_selection", "mean", "std", "untuned", "floor"]
        if args.holdout:
            columns.append("holdout")
        show(best_first[columns]
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    path = save_run(PROJECT_ROOT / config["output"]["results_dir"], run, config, "\n".join(report), tasks=tuple(tasks))
    print(f"\nScoreboard: {scoreboard}\nFull report: {path}")


if __name__ == "__main__":
    main()