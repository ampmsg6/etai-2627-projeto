"""Predicts test.csv with the saved models. Run with: python predict.py (after train.py)

Writes the Kaggle submission (ID, repeat_purchase_90d) and the spend predictions
(ID, repeat_purchase_90d, spend_next_90d) for the purchases predicted to return.
"""

import argparse

import joblib
import pandas as pd

from src.data import PROJECT_ROOT, load_config, load_processed
from src.evaluate import positive_scores
from src.preprocessing import split_features_target


def predict(models: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Probability, decision and expected spend for each row. Each row is predicted on its own."""
    probability = positive_scores(models["classifier"], X)
    will_return = (probability >= models["threshold"]).astype(int)
    # spend only makes sense for customers predicted to return
    spend = pd.Series(models["regressor"].predict(X), index=X.index).where(will_return == 1)
    return pd.DataFrame({"probability": probability, "will_return": will_return, "spend": spend}, index=X.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", help="Override the saved model path.")
    parser.add_argument("--submission-file", help="Override the Kaggle submission path.")
    parser.add_argument("--regression-file", help="Override the spend predictions path.")
    args = parser.parse_args()
    config = load_config()
    model_path = args.model_file or config["deployment"]["model_file"]
    models = joblib.load(PROJECT_ROOT / model_path)
    config = models.get("config", config)
    deployment = config["deployment"]
    test = load_processed(names=("test",), config=config)["test"]
    X, _, _ = split_features_target(test, config)
    result = predict(models, X)

    clf, reg = config["targets"]["classification"], config["targets"]["regression"]
    submission = pd.DataFrame({"ID": test["ID"], clf: result["will_return"]})
    regression = pd.DataFrame({"ID": test["ID"], clf: result["will_return"], reg: result["spend"]})
    regression = regression[regression[clf] == 1]

    # the same IDs as test.csv, each once, as Kaggle requires
    sample = pd.read_csv(PROJECT_ROOT / config["data_dir"] / config["files"]["sample_submission"])
    if len(submission) != len(sample) or set(submission["ID"]) != set(sample["ID"]):
        raise ValueError("The submission does not have exactly the IDs of test.csv.")

    out = {name: PROJECT_ROOT / deployment[name] for name in ("submission_file", "regression_file")}
    if args.submission_file:
        out["submission_file"] = PROJECT_ROOT / args.submission_file
    if args.regression_file:
        out["regression_file"] = PROJECT_ROOT / args.regression_file
    out["submission_file"].parent.mkdir(parents=True, exist_ok=True)
    out["regression_file"].parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out["submission_file"], index=False)
    regression.to_csv(out["regression_file"], index=False)
    print(f"{len(submission)} predictions, {submission[clf].mean():.1%} predicted to return")
    print(f"Saved to {out['submission_file']} and {out['regression_file']}")


if __name__ == "__main__":
    main()