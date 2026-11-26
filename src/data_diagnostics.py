"""
Data diagnostics for the EDA: each function finds one kind of problem and returns a table.
Nothing here changes the data. The cleaning decisions are made from these results.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LinearRegression


def missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values per column"""
    counts = df.isna().sum()
    table = pd.DataFrame({"missing": counts, "percent": 100 * counts / len(df)})
    return table[table["missing"] > 0].sort_values("missing", ascending=False)


def empty_rows(df: pd.DataFrame, non_attribute_columns: list) -> pd.Series:
    """Rows with all attributes missing"""
    attributes = df.drop(columns=[c for c in non_attribute_columns if c in df.columns])
    return attributes.isna().all(axis=1)


def duplicate_rows(df: pd.DataFrame, id_column: str, key_columns: list) -> dict:
    """Duplicate rows and repeated keys"""
    return {
        "exact duplicate rows (ignoring ID)": int(df.drop(columns=id_column).duplicated().sum()),
        f"repeated {' + '.join(key_columns)}": int(df.dropna(subset=key_columns).duplicated(subset=key_columns).sum()),
    }


def domain_rule_violations(df: pd.DataFrame, validity_rules: dict) -> pd.DataFrame:
    """Values outside the valid range for each column. One True/False column per rule: True where the row breaks it."""
    broken = pd.DataFrame(False, index=df.index, columns=[c for c in validity_rules if c in df.columns])
    for col in broken.columns:
        low, high = validity_rules[col]
        if low is not None:
            broken[col] |= df[col] < low
        if high is not None:
            broken[col] |= df[col] > high
    return broken


def domain_rule_report(df: pd.DataFrame, validity_rules: dict) -> pd.DataFrame:
    """Number of violations per rule"""
    broken = domain_rule_violations(df, validity_rules)
    rows = []
    for col in broken.columns:
        low, high = validity_rules[col]
        rule = " <= ".join(str(part) for part in (low, col, high) if part is not None)
        rows.append({"column": col, "rule": rule, "violations": int(broken[col].sum())})
    report = pd.DataFrame(rows).set_index("column")
    return report[report["violations"] > 0]


def consistency_violations(df: pd.DataFrame) -> pd.DataFrame:
    """Rules between columns. True where the row breaks the rule."""
    tol = 0.05  # rounding
    total = df["Total a Pagar"]
    net = df["Total Liquido"]
    gross = df["Total Bruto"]
    discounts = df["Total Desc_ Linha"] + df["Total Desc_ Global"]
    mean = df["prior_mean_purchase_value"]

    return pd.DataFrame({
        "Total a Pagar != Total Liquido + Total Imp_": (total - net - df["Total Imp_"]).abs() > tol,
        "Total Liquido != Total Bruto - discounts": (net - gross + discounts).abs() > tol,
        "Custo > Total Liquido (sold at a loss)": df["Custo"] > net,
        "prior_mean != prior_total_spend / prior_purchase_count":
            (mean - df["prior_total_spend"] / df["prior_purchase_count"]).abs() > tol,
        "prior_mean < prior_min": mean < df["prior_min_purchase_value"] - tol,
        "prior_mean > prior_max": mean > df["prior_max_purchase_value"] + tol,
        "spend_365d > prior_total_spend": df["spend_365d"] > df["prior_total_spend"] + tol,
        "days_since_previous_purchase > customer_tenure_days":
            df["days_since_previous_purchase"] > df["customer_tenure_days"],
        # a longer window can't have fewer purchases or less spend
        "purchase_count_30d > purchase_count_90d": df["purchase_count_30d"] > df["purchase_count_90d"],
        "purchase_count_90d > purchase_count_180d": df["purchase_count_90d"] > df["purchase_count_180d"],
        "purchase_count_180d > purchase_count_365d": df["purchase_count_180d"] > df["purchase_count_365d"],
        "purchase_count_365d > prior_purchase_count": df["purchase_count_365d"] > df["prior_purchase_count"],
        "spend_30d > spend_90d": df["spend_30d"] > df["spend_90d"] + tol,
        "spend_90d > spend_180d": df["spend_90d"] > df["spend_180d"] + tol,
        "spend_180d > spend_365d": df["spend_180d"] > df["spend_365d"] + tol,
    })


def first_purchase_history(df: pd.DataFrame) -> pd.DataFrame:
    """
    Missing history in first purchases vs. other purchases
    """
    first = df[df["prior_purchase_count"] == 0]
    history = [c for c in df.columns if c.startswith("prior_") or c.startswith("days_since")]
    return pd.DataFrame({
        "missing on first purchases (%)": 100 * first[history].isna().mean(),
        "missing on other purchases (%)": 100 * df.loc[df["prior_purchase_count"] > 0, history].isna().mean(),
    }).round(1)


def categorical_summary(train: pd.DataFrame, test: pd.DataFrame, columns: list, rare_count: int) -> pd.DataFrame:
    """Number of categories, rare categories and categories only in test."""
    rows = {}
    for col in columns:
        counts = train[col].value_counts()
        rows[col] = {
            "categories (train)": len(counts),
            f"rare (< {rare_count} rows)": int((counts < rare_count).sum()),
            "missing (train)": int(train[col].isna().sum()),
            "test rows with unseen category": int((~test[col].dropna().isin(counts.index)).sum()),
        }
    return pd.DataFrame(rows).T


def cramers_v(table: pd.DataFrame) -> float:
    """Cramer's V with bias correction."""
    chi2 = chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / min(k_corr - 1, r_corr - 1)))


def missingness_verdict(max_v: float) -> str:
    """Thresholds from the class notebook. Only the listed columns are tested, so a weak link doesn't prove MCAR."""
    if max_v >= 0.2:
        return "linked to an observed column (MAR)"
    if max_v >= 0.1:
        return "weak link, look closer"
    return "no clear link (consistent with MCAR)"


def missingness_mechanism(df: pd.DataFrame, columns: list, predictors: list) -> pd.DataFrame:
    """Chi-square and Cramer's V between missingness and each predictor (is missingness linked to other columns?)."""    
    rows = []
    for col in columns:
        missing = df[col].isna()
        if missing.nunique() < 2:
            continue
        best = {"strongest predictor": None, "cramers_v": 0.0, "p_value": np.nan}
        for predictor in predictors:
            if predictor == col:
                continue
            sub = pd.DataFrame({"missing": missing, "predictor": df[predictor]}).dropna()
            if sub["predictor"].nunique() < 2 or sub["missing"].nunique() < 2:
                continue
            table = pd.crosstab(sub["missing"], sub["predictor"])
            v = cramers_v(table)
            if v > best["cramers_v"]:
                best = {"strongest predictor": predictor, "cramers_v": round(v, 3),
                        "p_value": chi2_contingency(table)[1]}
        rows.append({"column": col, "missing": int(missing.sum()), **best,
                     "verdict": missingness_verdict(best["cramers_v"])})
    return pd.DataFrame(rows).set_index("column")


def variance_inflation(df: pd.DataFrame, columns: list) -> pd.Series:
    """VIF = 1 / (1 - R^2), complete rows only."""
    data = df[columns].dropna()
    vif = {}
    for col in columns:
        others = data.drop(columns=col)
        r2 = LinearRegression().fit(others, data[col]).score(others, data[col])
        vif[col] = np.inf if r2 > 1 - 1e-9 else 1 / (1 - r2)
    return pd.Series(vif).sort_values(ascending=False)


def category_variants(df: pd.DataFrame, columns: list, placeholder_tokens: list) -> pd.DataFrame:
    """Spelling variants and placeholder values ("?", "n/a", ...) in categorical columns."""
    tokens = {t.lower() for t in placeholder_tokens}
    rows = {}
    for col in columns:
        values = df[col].dropna().astype(str)
        normalised = values.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
        raw_count, normalised_count = values.nunique(), normalised.nunique()
        found = sorted(set(values[normalised.isin(tokens)]))
        rows[col] = {
            "categories": raw_count,
            "after normalising spaces/case": normalised_count,
            "spelling variants": raw_count - normalised_count,
            "placeholder tokens found": ", ".join(found) if found else "-",
        }
    return pd.DataFrame(rows).T


def target_correlations(df: pd.DataFrame, target: str, exclude: list) -> pd.Series:
    """Spearman correlation of each numeric column with the target."""
    numeric = df.select_dtypes("number").drop(columns=[c for c in exclude if c in df.columns])
    return numeric.corrwith(df[target], method="spearman").dropna().sort_values()

def category_shift(train: pd.DataFrame, test: pd.DataFrame, columns: list) -> pd.DataFrame:
    """How different the categories of test are from train."""
    rows = {}
    for col in columns:
        seen = set(train[col].dropna().unique())
        test_values = test[col].dropna()
        rows[col] = {
            "test rows in categories not in train (%)": round(100 * (~test_values.isin(seen)).mean(), 1),
            "largest category, train (%)": round(100 * train[col].value_counts(normalize=True).iloc[0], 1),
            "largest category, test (%)": round(100 * test_values.value_counts(normalize=True).iloc[0], 1),
        }
    return pd.DataFrame(rows).T


def outlier_summary(df: pd.DataFrame, columns: list, fence: float = 3.0) -> pd.DataFrame:
    """Values beyond Q3 + fence * IQR (or below Q1 - fence * IQR), and how far the maximum is from the 99th percentile."""
    rows = {}
    for col in columns:
        values = df[col].dropna()
        q1, q3, p99 = values.quantile(0.25), values.quantile(0.75), values.quantile(0.99)
        iqr = q3 - q1
        beyond = int(((values < q1 - fence * iqr) | (values > q3 + fence * iqr)).sum()) if iqr > 0 else np.nan
        rows[col] = {
            f"beyond {fence:g} IQR": beyond,
            "p99": p99,
            "max": values.max(),
            "max / p99": values.max() / p99 if p99 > 0 else np.nan,
        }
    return pd.DataFrame(rows).T.sort_values("max / p99", ascending=False).round(1)
