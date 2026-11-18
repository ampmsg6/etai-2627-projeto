"""Cleaning and preprocessing."""

import numpy as np
import pandas as pd


def drop_empty_rows(df: pd.DataFrame, non_attribute_columns: list) -> pd.DataFrame:
    """Training data only: drops rows with no attributes. Never use it on data to predict."""
    # 65 rows in train have only the ID and the targets.
    # the 10 duplicates the EDA first found were all among these rows.
    attributes = df.drop(columns=non_attribute_columns)
    return df[attributes.notna().any(axis=1)]


def repair_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fixes values that can be recovered from other columns."""
    out = df.copy()

    # 78 rows have a wrong mean (sign flipped, 1e9 or inflated 8-25x);
    # the mean is always prior_total_spend / prior_purchase_count, so we rebuild it
    has_history = out["prior_purchase_count"] > 0
    rebuilt = out["prior_total_spend"] / out["prior_purchase_count"]
    out.loc[has_history, "prior_mean_purchase_value"] = rebuilt[has_history]

    # 15 negatives are the right value with the sign flipped
    out["spend_365d"] = out["spend_365d"].abs()

    # spending more in a year than in all time is impossible (54 rows with 1e9 or inflated values)
    impossible = out["spend_365d"] > out["prior_total_spend"] + 0.05
    out.loc[impossible, "spend_365d"] = np.nan

    # spend_365d can be rebuilt in two cases:
    # every past purchase was in the last year -> equals prior_total_spend
    # no purchase between 180 and 365 days ago -> equals spend_180d
    missing = out["spend_365d"].isna()
    all_in_last_year = out["purchase_count_365d"] == out["prior_purchase_count"]
    none_180_to_365 = out["purchase_count_365d"] == out["purchase_count_180d"]
    out.loc[missing & all_in_last_year, "spend_365d"] = out["prior_total_spend"]
    out.loc[missing & ~all_in_last_year & none_180_to_365, "spend_365d"] = out["spend_180d"]

    return out


def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Values outside the [min, max] rules in config.yaml become NaN."""
    # runs after repair_values, so it catches what can't be recovered 
    out = df.copy()
    for col, (low, high) in rules.items():
        if col not in out.columns:
            continue
        invalid = pd.Series(False, index=out.index)
        if low is not None:
            invalid |= out[col] < low
        if high is not None:
            invalid |= out[col] > high
        out.loc[invalid, col] = np.nan
    return out


def clean_dataset(df: pd.DataFrame, rules: dict, drop_columns: list) -> pd.DataFrame:
    """All row-preserving cleaning, so it runs the same on train and test."""
    out = repair_values(df)
    out = flag_invalid_values(out, rules)
    # columns with no useful information
    return out.drop(columns=[c for c in drop_columns if c in out.columns])
