"""Trains and evaluates the models set in config.yaml. Run with: python main.py"""

import shutil
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd

from src.data import PROJECT_ROOT, load_config, load_processed
from src.evaluate import cross_validate_model, evaluate_holdout, tune_threshold
from src.models import build_pipeline
from src.preprocessing import split_features_target
from src.results import save_run, save_scores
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

    # every run is saved: one row per task on the scoreboard and the full report (src/results.py)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    scoreboard = PROJECT_ROOT / config["output"]["scoreboard"]
    validation = config["validation"]
    # runs can only be compared on the same data and folds, so each row records them
    setup = (f"{len(X)} rows, {validation['n_splits']} folds x {validation['block_months']} months, "
             f"gap {validation['gap_days']} days, holdout {validation['holdout_months']} months")
    report = []

    def show(text=""):
        """Prints a line and keeps it for the run's report."""
        print(text)
        report.append(str(text))

    for task, y in [("classification", y_clf), ("regression", y_reg)]:
        pipeline, study = tuned_pipeline(config, X, y, folds, task, memory=cache_dir)
        model_name = config["models"][task]["type"]
        metric = validation["selection_metric"][task]
        if study is not None:
            report.append(f"\n{task}: hyperparameters tuned on the validation folds: {study.best_params}")

        floor = build_pipeline(config, X, task, config["models"]["floor"][task])

        # validation folds: used to compare models and pick the best one
        # a tuned model is scored with nested CV: the folds that chose its hyperparameters would be optimistic
        nested = nested_scores(config, X, y, dates, folds, task, memory=cache_dir)
        if nested is None:
            cv = cross_validate_model(pipeline, X, y, folds, task)
        else:
            cv = {"summary": nested["summary"].drop(index="inner_best"), "fold_scores": nested["fold_scores"]}
        cv_floor = cross_validate_model(floor, X, y, folds, task)
        # Kaggle scores F1, so the cut between 0 and 1 is chosen on the validation folds
        threshold = None
        if task == "classification":
            threshold = tune_threshold(pipeline, X, y, folds)
            show(f"\nF1 threshold chosen on the validation folds: {threshold:.3f}")

        # holdout: final check of the chosen model, never used to choose
        holdout = evaluate_holdout(pipeline, X, y, holdout_train, holdout_valid, task, threshold)
        holdout_floor = evaluate_holdout(floor, X, y, holdout_train, holdout_valid, task)

        show(f"\n{task}: {model_name} vs dummy floor")
        show(f"{'nested ' if nested is not None else ''}cross-validation (mean over the folds):")
        show(pd.DataFrame({model_name: cv["summary"]["mean"], "std": cv["summary"]["std"],
                           "floor": cv_floor["summary"]["mean"]}).round(3).to_string())
        if nested is not None:
            show(f"optimism check on {metric}: the tuner believed {nested['summary'].loc['inner_best', 'mean']:.3f}, "
                 f"the outer folds gave {cv['summary'].loc[metric, 'mean']:.3f}")
            show("chosen in each outer fold:")
            show(nested["chosen"].round(3).to_string())
        show("holdout:")
        show(pd.DataFrame({model_name: holdout["metrics"], "floor": holdout_floor["metrics"]}).round(3).to_string())

        # one row on the scoreboard, with the score on each fold so two runs can be compared fold by fold
        fold_scores = cv["fold_scores"][metric]
        known = y.notna().to_numpy()   # regression: only rows with a known spend are trained and scored
        selection = config.get("feature_selection", {})
        save_scores(scoreboard, {
            "run": run, "task": task, "model": model_name,
            "params": str(config["models"][task].get("params")),
            "tuned_params": str(study.best_params) if study is not None else "",
            "feature_selection": f"min_votes {selection['min_votes'][task]}" if selection.get("enabled") else "off",
            "nested": nested is not None, "setup": setup, "metric": metric,
            "mean": fold_scores.mean(), "std": fold_scores.std(),
            **{f"fold_{fold}": score for fold, score in fold_scores.items()},
            "floor": cv_floor["summary"].loc[metric, "mean"],
            "holdout": holdout["metrics"][metric],
            "threshold": threshold,
            # for corrected_paired_test: validation rows / training rows, averaged over the folds
            "test_train_ratio": float(np.mean([known[v].sum() / known[t].sum() for t, v in folds])),
        })

    shutil.rmtree(cache_dir, ignore_errors=True)

    # the runs on the same data and folds, best first
    runs = pd.read_csv(scoreboard, dtype={"run": str})
    for task in ("classification", "regression"):
        same = runs[(runs["task"] == task) & (runs["setup"] == setup)]
        best_first = same.sort_values("mean", ascending=same["metric"].iloc[0] in ("rmse", "mae"))
        show(f"\nscoreboard, {task} ({same['metric'].iloc[0]}), best first:")
        show(best_first[["run", "model", "nested", "mean", "std", "floor", "holdout"]]
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    path = save_run(PROJECT_ROOT / config["output"]["results_dir"], run, config, "\n".join(report))
    print(f"\nScoreboard: {scoreboard}\nFull report: {path}")


if __name__ == "__main__":
    main()