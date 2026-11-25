"""Validation by time: train on the past, validate on the future."""

import numpy as np
import pandas as pd


def _clean_dates(dates) -> pd.Series:
    dates = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    if dates.isna().any():
        raise ValueError("Some purchases have no date, so they cannot be placed in time.")
    return dates


def time_holdout(dates, valid_months: int, gap_days: int):
    """
    One split: validate on the last valid_months, train on what is before.
    The gap is left out because a row's target looks 90 days ahead, into the validation period.
    Returns positions (not index labels) of the train and validation rows.
    """
    dates = _clean_dates(dates)
    valid_start = dates.max() - pd.DateOffset(months=valid_months)
    train = np.flatnonzero(dates <= valid_start - pd.Timedelta(days=gap_days))
    valid = np.flatnonzero(dates > valid_start)
    return train, valid


def time_splits(dates, n_splits: int, block_months: int, gap_days: int) -> list:
    """
    Expanding window: the last n_splits * block_months are validated one block at a time,
    each block trained on everything before it (minus the gap).
    The list works as cv= in scikit-learn (cross_val_score, GridSearchCV, ...).
    """
    dates = _clean_dates(dates)
    first_start = dates.max() - pd.DateOffset(months=n_splits * block_months)
    splits = []
    for k in range(n_splits):
        start = first_start + pd.DateOffset(months=k * block_months)
        end = first_start + pd.DateOffset(months=(k + 1) * block_months)
        train = np.flatnonzero(dates <= start - pd.Timedelta(days=gap_days))
        valid = np.flatnonzero((dates > start) & (dates <= end))
        splits.append((train, valid))
    return splits


def get_splits(dates, config: dict):
    """Holdout and cross-validation splits, as set in the validation section of config.yaml."""
    cfg = config["validation"]
    holdout_train, holdout_valid = time_holdout(dates, cfg["holdout_months"], cfg["gap_days"])
    dates = _clean_dates(dates)
    local = time_splits(dates.iloc[holdout_train], cfg["n_splits"], cfg["block_months"], cfg["gap_days"])
    folds = [(holdout_train[train], holdout_train[valid]) for train, valid in local]
    return (holdout_train, holdout_valid), folds