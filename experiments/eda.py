"""
Exploratory data analysis. Read-only: the CSV files are never modified.

    python -m experiments.eda

Writes a summary to results/eda/summary.txt and figures to results/eda/.
Every issue found here should become a rule in clean_dataset() (src/preprocessing.py),
with its reason written in the README's "Preprocessing decisions" table.
"""
import matplotlib

matplotlib.use("Agg")   # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import load_config, load_data, output_dir


def section(title: str, body) -> str:
    text = body.to_string() if hasattr(body, "to_string") else str(body)
    return f"\n## {title}\n{text}\n"


def main() -> int:
    config = load_config()
    data_config = config["data"]
    tables = load_data(data_config)
    train, test, clientes = tables["train"], tables["test"], tables["clientes"]
    clf, reg = data_config["targets"]["classification"], data_config["targets"]["regression"]
    date, customer = data_config["date_column"], data_config["customer_column"]
    out_dir = output_dir(config, "results_dir") / "eda"
    out_dir.mkdir(exist_ok=True)

    numeric = train.select_dtypes("number").drop(columns=[data_config["id_column"], customer])
    attributes = train.drop(columns=[data_config["id_column"], customer, clf, reg])

    report = "# EDA\n"
    report += section("Shapes", pd.Series({name: t.shape for name, t in tables.items()}))
    report += section("Date range", pd.DataFrame(
        {"first": [train[date].min(), test[date].min()], "last": [train[date].max(), test[date].max()]},
        index=["train", "test"]))
    report += section("Missing values (train, top 20)", train.isna().sum().sort_values(ascending=False).head(20))
    report += section("Rows with no attributes", int(attributes.isna().all(axis=1).sum()))
    report += section("Duplicate rows (ignoring ID)", int(train.drop(columns=data_config["id_column"]).duplicated().sum()))
    report += section("Negative values per column", (numeric < 0).sum()[lambda s: s > 0])
    report += section("Values >= 1e9 (possible sentinels)", (numeric >= 1e9).sum()[lambda s: s > 0])
    report += section("Classification target", train[clf].value_counts(normalize=True))
    report += section("Returning customers with missing spend", int((train[clf].eq(1) & train[reg].isna()).sum()))
    report += section("Future spend (returning customers)", train[reg].describe())
    report += section("Test customers already in train", f"{test[customer].isin(train[customer]).mean():.1%}")
    report += section("Categorical cardinality", train.select_dtypes(exclude="number").nunique())
    report += section("clientes.csv missing values", clientes.isna().sum())
    report += section("Spearman correlation with the classification target",
                      numeric.corr(method="spearman")[clf].drop(clf).sort_values())
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    train[reg].dropna().plot.hist(bins=50, ax=axes[0], title="Future spend (EUR)")
    np.log1p(train[reg].dropna()).plot.hist(bins=50, ax=axes[1], title="log1p(future spend)")
    fig.tight_layout()
    fig.savefig(out_dir / "spend_distribution.png", dpi=120)

    fig, ax = plt.subplots(figsize=(10, 4))
    train.set_index(date)[clf].resample("QE").mean().plot(ax=ax, title="90-day repeat rate per quarter")
    fig.tight_layout()
    fig.savefig(out_dir / "repeat_rate_over_time.png", dpi=120)

    print(report)
    print(f"Summary and figures in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
