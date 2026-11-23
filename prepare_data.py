"""Cleans train.csv and test.csv and saves them. Run with: python prepare_data.py

Writes train_clean.csv and test_clean.csv to data/processed/ and cleaning_report.txt to results/clean/.
The original files are not changed.
"""

import pandas as pd

from src.data import PROJECT_ROOT, load_config, load_data
from src.preprocessing import prepare_dataset, regression_rows


def main():
    config = load_config()
    clf, reg = config["targets"]["classification"], config["targets"]["regression"]
    processed_dir = PROJECT_ROOT / config["processed"]["dir"]
    report_dir = PROJECT_ROOT / "results" / "clean"
    processed_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    tables = load_data()
    raw_train = tables["train"]
    train = prepare_dataset(raw_train, tables["clientes"], config, is_train=True)
    test = prepare_dataset(tables["test"], tables["clientes"], config, is_train=False)

    # train rows that were not dropped, to count what was rebuilt
    kept = raw_train[raw_train[config["eda"]["id_column"]].isin(train[config["eda"]["id_column"]])]
    returned_without_spend = lambda df: int(((df[clf] == 1) & df[reg].isna()).sum())
    before, after = returned_without_spend(kept), returned_without_spend(train)

    summary = pd.Series({
        "train rows (original)": len(raw_train),
        "train rows without any attribute (dropped)": len(raw_train) - len(train),
        "train rows (clean)": len(train),
        "test rows (clean)": len(test),
        f"{clf} = 1 and {reg} missing, before": before,
        "  rebuilt from the other purchases": before - after,
        "  still missing (left out of the regression)": after,
        "rows the regression learns from": int(regression_rows(train[clf], train[reg]).sum()),
        "columns (clean)": train.shape[1],
    })
    report = f"Cleaning summary\n{'=' * 60}\n{summary.to_string()}\n"
    (report_dir / "cleaning_report.txt").write_text(report, encoding="utf-8")

    train.to_csv(processed_dir / config["processed"]["train"], index=False)
    test.to_csv(processed_dir / config["processed"]["test"], index=False)
    print(report)
    print(f"Saved to {processed_dir} and {report_dir}")


if __name__ == "__main__":
    main()