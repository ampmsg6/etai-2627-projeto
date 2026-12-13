"""Compares the models on the scoreboard with the corrected paired t-test. Run with: python compare.py

Uses the rows of results/runs.csv that share the same setup (same data, folds and tuning), keeps the
latest run of each model, and tests the best model against each of the others, fold by fold.
Writes results/model_comparison.csv and prints the table.
"""

import argparse

import pandas as pd

from src.data import PROJECT_ROOT, load_config
from src.evaluate import corrected_paired_test

LOWER_IS_BETTER = ("rmse", "mae")
# preprocessing columns of runs.csv: runs of the same model that differ in one of them are different candidates
PREPROCESSING = ("encoder", "scaler", "imputer", "outliers")


def compare_task(runs: pd.DataFrame, task: str, setup: str | None = None, alpha: float = 0.05,
                 since: str | None = None) -> pd.DataFrame:
    """Best model of one task against each of the others, on the same folds."""
    rows = runs[runs["task"] == task]
    if since:
        # runs are named YYYYMMDD_HHMMSS, so the text order is the time order
        rows = rows[rows["run"] >= since]
    if rows.empty:
        raise ValueError(f"No {task} runs on the scoreboard" + (f" since {since}." if since else "."))
    # runs are only comparable on the same data, folds and tuning; by default, the setup of the latest run
    setup = setup or rows.sort_values("run")["setup"].iloc[-1]
    rows = rows[rows["setup"] == setup].copy()
    # a candidate is a model with its preprocessing; the settings that differ between runs go in its name
    varying = [c for c in PREPROCESSING if c in rows.columns and rows[c].astype(str).nunique() > 1]
    rows["model"] = rows["model"] + rows[varying].astype(str).apply(
        lambda r: f" [{', '.join(f'{c} {v}' for c, v in r.items())}]" if varying else "", axis=1)
    # one row per candidate: its latest run
    rows = rows.sort_values("run").groupby("model").tail(1)

    metric = rows["metric"].iloc[0]
    lower = metric in LOWER_IS_BETTER
    rows = rows.sort_values("mean", ascending=lower).reset_index(drop=True)
    folds = [c for c in rows.columns if c.startswith("fold_")]
    best = rows.iloc[0]
    # the test assumes higher is better, so errors are passed with a minus sign
    sign = -1 if lower else 1

    table = []
    for _, other in rows.iterrows():
        line = {"task": task, "model": other["model"], "run": other["run"], "metric": metric,
                "mean": other["mean"], "std": other["std"], "holdout": other.get("holdout")}
        if other["model"] == best["model"]:
            line.update({"diff_vs_best": 0.0, "best_wins": "", "t": None, "p_value": None, "verdict": "best"})
        else:
            test = corrected_paired_test(sign * best[folds].astype(float), sign * other[folds].astype(float),
                                         float(best["test_train_ratio"]))
            line.update({"diff_vs_best": other["mean"] - best["mean"], "best_wins": test["wins"],
                         "t": test["t"], "p_value": test["p_value"],
                         "verdict": "best is better" if test["p_value"] < alpha else "no significant difference"})
        table.append(line)
    out = pd.DataFrame(table)
    out.attrs["setup"] = setup
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("classification", "regression"))
    parser.add_argument("--setup", help="Setup text from runs.csv (default: the setup of the latest run).")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level of the test.")
    parser.add_argument("--since", help="Only runs from this one on, e.g. 20261210_200000.")
    args = parser.parse_args()

    config = load_config()
    runs = pd.read_csv(PROJECT_ROOT / config["output"]["scoreboard"], dtype={"run": str})
    tasks = [args.task] if args.task else ["classification", "regression"]

    tables = []
    for task in tasks:
        table = compare_task(runs, task, args.setup, args.alpha, args.since)
        print(f"\n{task} ({table['metric'].iloc[0]}), setup: {table.attrs['setup']}")
        print(table.drop(columns=["task", "metric"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        tables.append(table)

    path = PROJECT_ROOT / config["output"]["results_dir"] / "model_comparison.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(path, index=False)
    print(f"\nCorrected paired t-test (Nadeau & Bengio, 2003), alpha = {args.alpha}. Saved to {path}")


if __name__ == "__main__":
    main()
