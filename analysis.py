"""
Can the commercial team trust the predictions? Run with: python analysis.py (after train.py)

Three checks of the final models, on out-of-sample predictions (validation folds and holdout):
1. stability over time: are the scores similar in every period?
2. calibration: when the model says 70%, do about 70% of those customers return?
3. spend uncertainty: an interval from the forest's trees, how often the real spend falls inside,
   and the same interval scaled on earlier periods to reach the target coverage (conformal prediction).

Writes analysis_report.txt and the figures to results/analysis/. Nothing here changes the models.
"""

import matplotlib

matplotlib.use("Agg")   # save the figures without opening windows
import joblib
import matplotlib.pyplot as plt
import numpy as np

from src.data import PROJECT_ROOT, load_config, load_processed
from src.preprocessing import split_features_target
from src.reliability import (calibration, classification_stability, conformal_intervals, out_of_sample,
                             periods, regression_stability, spend_intervals)
from src.validation import get_splits


def section(title: str, content) -> str:
    """Title and table for one section of the report."""
    text = content.to_string(float_format=lambda v: f"{v:.3f}") if hasattr(content, "to_string") else str(content)
    return f"\n{'=' * 70}\n{title}\n{'=' * 70}\n{text}\n"


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    config = load_config()
    settings = config["analysis"]
    out_dir = PROJECT_ROOT / settings["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    models = joblib.load(PROJECT_ROOT / config["deployment"]["model_file"])
    config = models.get("config", config)   # the settings the final models were trained with
    train = load_processed(names=("train",), config=config)["train"]
    X, y_clf, y_reg = split_features_target(train, config)
    dates = train[config["eda"]["date_column"]]
    holdout, folds = get_splits(dates, config)
    period_list = periods(dates, folds, holdout)
    threshold = models["threshold"]

    # the final pipelines, refitted period by period with the same hyperparameters
    classifiers = out_of_sample(models["classifier"], X, y_clf, period_list)
    regressors = out_of_sample(models["regressor"], X, y_reg, period_list)
    report = [section("Settings", f"Models: {config['models']['classification']['type']} (classification), "
                      f"{config['models']['regression']['type']} (regression)\n"
                      f"F1 threshold: {threshold:.3f}\n"
                      "Each period is predicted by the final pipeline refitted on the rows before it.\n"
                      "The hyperparameters were tuned on these folds, so the fold scores are slightly optimistic;\n"
                      "the nested CV in main.py gives the honest estimate.")]

    # 1. stability over time
    clf_table = classification_stability(classifiers, X, y_clf, threshold)
    reg_table = regression_stability(regressors, X, y_reg)
    report.append(section("1. Stability over time: classification", clf_table))
    report.append(section("1. Stability over time: regression (customers who returned)", reg_table))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = [f"{p}\n{d}" for p, d in zip(clf_table.index, clf_table["dates"])]
    for metric in ("roc_auc", "f1", "repeat rate"):
        axes[0].plot(labels, clf_table[metric], marker="o", label=metric)
    axes[0].set_title("Classification by period")
    axes[0].set_ylim(0, 1)
    axes[0].legend()
    axes[1].plot(labels, reg_table["rmse"], marker="o", label="RMSE")
    axes[1].plot(labels, reg_table["mae"], marker="o", label="MAE")
    axes[1].plot(labels, reg_table["mean spend"], marker="o", linestyle="--", label="mean spend")
    axes[1].set_title("Regression by period (EUR)")
    axes[1].legend()
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
    save_figure(fig, out_dir / "stability_over_time.png")

    # 2. calibration of the probabilities
    calib = calibration(classifiers, X, y_clf, settings["calibration_bins"])
    report.append(section("2. Calibration of the probabilities (lower Brier and ECE = more reliable)",
                          calib["table"]))

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color="grey", linestyle=":", label="perfect")
    for key, label in [("curve_raw", "model"), ("curve_recalibrated", "recalibrated (earlier periods)")]:
        observed, predicted = calib[key]
        ax.plot(predicted, observed, marker="o", label=label)
    ax.set_xlabel("predicted probability of returning")
    ax.set_ylabel("observed share that returned")
    ax.set_title("Reliability diagram (folds 2-4 and holdout)")
    ax.legend()
    save_figure(fig, out_dir / "calibration.png")

    # 3. uncertainty of the spend
    lower, upper = settings["interval"]
    intervals = spend_intervals(regressors, X, y_reg, lower, upper)
    report.append(section(f"3. Spend interval: quantiles {lower:.0%}-{upper:.0%} of the trees "
                          f"(coverage = share of real spends inside)", intervals["table"]))

    target = upper - lower
    conformal = conformal_intervals(regressors, X, y_reg, target)
    report.append(section(f"3. Spend interval scaled on the earlier periods to cover {target:.0%} "
                          "(normalised conformal prediction)", conformal["table"]))

    points = conformal["points"]
    points = points[points["period"] == "holdout"].sort_values("prediction")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    order = np.arange(len(points))
    ax.fill_between(order, points["low"], points["high"], alpha=0.3, label=f"{target:.0%} interval (conformal)")
    ax.plot(order, points["prediction"], label="prediction")
    ax.scatter(order, points["truth"], s=4, color="black", label="real spend")
    ax.set_yscale("log")
    ax.set_xlabel("holdout customers who returned, sorted by prediction")
    ax.set_ylabel("spend in the next 90 days (EUR, log scale)")
    ax.set_title("Spend predictions and intervals on the holdout")
    ax.legend()
    save_figure(fig, out_dir / "spend_intervals.png")

    path = out_dir / "analysis_report.txt"
    path.write_text("".join(report), encoding="utf-8")
    print("".join(report))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
