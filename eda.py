"""
Exploratory data analysis. Run with: python eda.py

Writes eda_report.txt and the figures to results/eda/. The data is not changed.
"""

import matplotlib

matplotlib.use("Agg")   # save the figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import PROJECT_ROOT, load_config, load_data
from src.data_diagnostics import (
    categorical_summary,
    category_shift,
    category_variants,
    consistency_violations,
    domain_rule_report,
    domain_rule_violations,
    duplicate_rows,
    empty_rows,
    first_purchase_history,
    missing_values,
    missingness_mechanism,
    outlier_summary,
    target_correlations,
    variance_inflation,
)


def section(title: str, content) -> str:
    """Title and table for one section of the report."""
    text = content.to_string() if hasattr(content, "to_string") else str(content)
    return f"\n{'=' * 70}\n{title}\n{'=' * 70}\n{text}\n"


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    config = load_config()
    eda = config["eda"]
    clf, reg = config["targets"]["classification"], config["targets"]["regression"]
    id_col, customer, date = eda["id_column"], eda["customer_column"], eda["date_column"]
    out_dir = PROJECT_ROOT / eda["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = load_data()
    train, test, clientes = tables["train"], tables["test"], tables["clientes"]
    for df in (train, test):
        df[date] = pd.to_datetime(df[date], errors="coerce")
    not_attributes = [id_col, customer, clf, reg]

    # sections that look at the targets use only the rows before the holdout (same cut as src/validation.py),
    # so nothing about the holdout's targets can influence a decision
    validation = config["validation"]
    holdout_start = train[date].max() - pd.DateOffset(months=validation["holdout_months"])
    seen = train[train[date] <= holdout_start - pd.Timedelta(days=validation["gap_days"])]

    # 1. overview
    report = section("1. Overview (rows, columns)", pd.DataFrame(
        {name: df.shape for name, df in tables.items()}, index=["rows", "columns"]).T)
    report += section("Test customers already seen in train",
                      f"{test[customer].isin(train[customer]).mean():.1%} of test rows")

    # 2. missing values
    empty = empty_rows(train, not_attributes)
    report += section("2. Missing values (train)", missing_values(train))
    report += section("Train rows with no purchase attributes at all", int(empty.sum()))
    report += section("Missing history: first purchases vs the rest", first_purchase_history(train[~empty]))
    report += section("Missing values (test)", missing_values(test))

    # is missingness linked to other columns?
    rows = train[~empty].copy()
    rows["purchase_year"] = rows[date].dt.year
    rows["is_first_purchase"] = rows["prior_purchase_count"] == 0
    gaps = [c for c in missing_values(rows).index if c not in (clf, reg)]
    predictors = eda["missingness_predictors"]
    report += section("Missingness mechanism (chi-square + Cramer's V), all purchases",
                      missingness_mechanism(rows, gaps, predictors))
    repeat_rows = rows[~rows["is_first_purchase"]]
    report += section("Missingness mechanism, only customers with purchase history",
                      missingness_mechanism(repeat_rows, [c for c in gaps if repeat_rows[c].isna().any()],
                                            [p for p in predictors if p != "is_first_purchase"]))

    # 3. duplicates
    report += section("3. Duplicates (train, without the empty rows)",
                      pd.Series(duplicate_rows(train[~empty], id_col, [customer, date])))

    # 4. invalid values
    rules = config["cleaning"]["validity_rules"]
    report += section("4. Domain rule violations (train)", domain_rule_report(train, rules))
    report += section("Domain rule violations (test)", domain_rule_report(test, rules))

    # 5. consistency between columns
    report += section("5. Consistency rules between columns (train)", consistency_violations(train).sum())
    report += section("Consistency rules between columns (test)", consistency_violations(test).sum())

    loss = consistency_violations(seen)["Custo > Total Liquido (sold at a loss)"]
    report += section("Rows sold at a loss: repeat rate vs the other rows (rows before the holdout)", pd.Series({
        "rows sold at a loss": int(loss.sum()),
        "repeat rate, sold at a loss": seen.loc[loss, clf].mean(),
        "repeat rate, other rows": seen.loc[~loss, clf].mean(),
    }).round(3))

    # 6. multicollinearity, only on rows without invalid values
    numeric_attributes = [c for c in train.select_dtypes("number").columns if c not in not_attributes]
    breaks_a_rule = (domain_rule_violations(train, rules).any(axis=1)
                     | consistency_violations(train).any(axis=1))
    valid = train[~empty & ~breaks_a_rule]
    corr = valid[numeric_attributes].corr()
    pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
             .rename("pearson").to_frame())
    report += section("6. Most correlated pairs of numeric columns (|r| >= 0.9)",
                      pairs[pairs["pearson"].abs() >= 0.9].sort_values("pearson", ascending=False).round(3))
    report += section("Variance inflation factor (VIF > 10 = strong multicollinearity, inf = exact combination)",
                      variance_inflation(valid, numeric_attributes).round(1))

    report += section("Outliers (train, rows breaking no rule)", outlier_summary(valid, numeric_attributes))

    # 7. categorical columns
    report += section("7. Categorical columns", categorical_summary(
        train, test, eda["categorical_columns"], eda["rare_category_count"]))

    report += section("Train vs test: categories not seen in train", category_shift(
        train, test, eda["categorical_columns"]))

    report += section("Category spelling and placeholders (train + test)", category_variants(
        pd.concat([train, test]), eda["categorical_columns"], eda["placeholder_tokens"]))
    clientes_text = [c for c in clientes.columns if not pd.api.types.is_numeric_dtype(clientes[c])]
    report += section("Category spelling and placeholders (clientes.csv)",
                      category_variants(clientes, clientes_text, eda["placeholder_tokens"]))

    # 8. time
    report += section("8. Date range", pd.DataFrame(
        {"first": [train[date].min(), test[date].min()], "last": [train[date].max(), test[date].max()]},
        index=["train", "test"]))
    by_year = seen.groupby(seen[date].dt.year.astype("Int64"))
    yearly = pd.DataFrame({
        "purchases": by_year[clf].count(),
        "repeat rate": by_year[clf].mean(),
        f"mean {reg} (returned)": by_year[reg].mean(),
        f"median {reg} (returned)": by_year[reg].median(),
    })
    report += section("Purchases, repeat rate and spend per year (rows before the holdout)", yearly.round(2))

    # purchases per customer
    per_customer = train[~empty].groupby(customer).size()
    bins = pd.cut(per_customer, [0, 1, 5, 10, 20, 50, np.inf], labels=["1", "2-5", "6-10", "11-20", "21-50", "50+"])
    report += section("Purchases per customer (train)", pd.Series({
        "customers": len(per_customer),
        "mean purchases per customer": round(per_customer.mean(), 1),
        "median": per_customer.median(),
        "max": per_customer.max(),
        "share of rows from customers with 10+ purchases": f"{per_customer[per_customer >= 10].sum() / per_customer.sum():.1%}",
    }))
    report += section("Customers by number of purchases (train)", bins.value_counts().sort_index().rename("customers"))

    # 9. targets
    report += section(f"9. Classification target: {clf} (rows before the holdout: {len(seen)})",
                      seen[clf].value_counts(normalize=True).round(3))
    agreement = pd.crosstab(seen[clf], seen[reg].notna().map({True: "spend known", False: "spend missing"}))
    report += section(f"Targets agree with each other? ({clf} vs {reg})", agreement)
    spend = seen[reg].dropna()
    report += section(f"Regression target: {reg} (customers who returned)", spend.describe().round(2))
    report += section("Skewness of the spend: raw vs log1p",
                      pd.Series({"raw": spend.skew(), "log1p": np.log1p(spend).skew()}).round(2))
    report += section(f"Spearman correlation with {clf} (rows before the holdout)",
                      target_correlations(seen, clf, not_attributes).round(3))
    report += section(f"Spearman correlation with {reg} (customers who returned)",
                      target_correlations(seen[seen[reg].notna()], reg, not_attributes).round(3))

    # 10. random_noise
    noise = seen["random_noise"]
    report += section("10. random_noise vs the targets", pd.Series({
        f"Spearman with {clf}": noise.corr(seen[clf], method="spearman"),
        f"Spearman with {reg}": noise.corr(seen[reg], method="spearman"),
        "mean when target = 0": noise[seen[clf] == 0].mean(),
        "mean when target = 1": noise[seen[clf] == 1].mean(),
    }).round(3))

    # 11. clientes.csv
    report += section("11. clientes.csv: categories and missing values", pd.DataFrame({
        "unique": clientes.nunique(), "missing (%)": (100 * clientes.isna().mean()).round(1)}))

    (out_dir / "eda_report.txt").write_text(report, encoding="utf-8")

    # figures
    fig, ax = plt.subplots(figsize=(8, 6))
    missing_values(train)["percent"].sort_values().plot.barh(ax=ax, title="Missing values per column (train, %)")
    save_figure(fig, out_dir / "missing_values.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    seen[clf].value_counts().sort_index().plot.bar(ax=axes[0], title=f"{clf}", rot=0)
    seen.set_index(date)[clf].resample("QE").mean().plot(ax=axes[1], title="90-day repeat rate per quarter")
    save_figure(fig, out_dir / "classification_target.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    spend.plot.hist(bins=50, ax=axes[0], title=f"{reg} (EUR)")
    np.log1p(spend).plot.hist(bins=50, ax=axes[1], title=f"log1p({reg})")
    save_figure(fig, out_dir / "regression_target.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for value, group in seen.groupby(clf)["random_noise"]:
        group.plot.hist(bins=40, alpha=0.5, ax=ax, label=f"{clf} = {value}")
    ax.set_title("random_noise by classification target")
    ax.legend()
    save_figure(fig, out_dir / "random_noise.png")

    fig, ax = plt.subplots(figsize=(8, 8))
    target_correlations(seen, clf, not_attributes).plot.barh(
        ax=ax, title=f"Spearman correlation with {clf}")
    save_figure(fig, out_dir / "correlations_classification.png")

    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
    fig.colorbar(image, ax=ax, label="Pearson correlation", shrink=0.8)
    ax.set_title("Correlation between numeric columns (train, rows breaking no rule)")
    save_figure(fig, out_dir / "correlation_heatmap.png")

    print(report)
    print(f"\nReport and figures saved to {out_dir}")


if __name__ == "__main__":
    main()