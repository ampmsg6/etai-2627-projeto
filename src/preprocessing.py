"""
Preprocessing -- raw purchases in, model-ready data out.

  1. `clean_dataset` -- row-preserving cleanup (sentinels and impossible values -> NaN).
     Runs on training data, test data and a single new purchase alike.
  2. `drop_invalid_rows` -- TRAINING DATA ONLY: duplicates and rows with no attributes.
     A test row always needs a prediction, so it is never dropped.
  3. `add_engineered_features` -- fixed formulas on the row itself (nothing learned), so
     they are computable at purchase time and safe before any split.
  4. `split_dev_holdout` -- the most recent dates are kept aside for the final evaluation.
  5. `build_preprocessor` -- imputation, scaling and encoding. It learns from the data, so it
     lives inside the Pipeline and is re-fitted on the training rows of every fold.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from src.data import attach_clients


def clean_dataset(df: pd.DataFrame, diagnostics_config: dict) -> pd.DataFrame:
    """Placeholder amounts and impossible values become NaN; imputation happens in the Pipeline."""
    out = df.copy()
    numeric = out.select_dtypes("number").columns
    sentinels = diagnostics_config.get("sentinel_values") or []
    out[numeric] = out[numeric].mask(out[numeric].isin(sentinels))

    for col in diagnostics_config.get("non_negative_columns") or []:
        if col in out.columns:
            out.loc[out[col] < 0, col] = np.nan
    return out


def drop_invalid_rows(df: pd.DataFrame, data_config: dict) -> pd.DataFrame:
    """TRAINING DATA ONLY. Drops exact duplicates (ignoring the row ID) and rows with no attributes."""
    targets = data_config["targets"].values()
    not_attributes = [data_config["id_column"], data_config["customer_column"], *targets]
    attributes = df.drop(columns=[c for c in not_attributes if c in df.columns])

    empty = attributes.isna().all(axis=1)
    duplicated = df.drop(columns=data_config["id_column"]).duplicated()
    return df.loc[~(empty | duplicated)].reset_index(drop=True)


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator > 0)


def add_engineered_features(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    """
    New columns from fixed formulas on the same row. Missing inputs give NaN, imputed later.
      - month, day_of_week:      seasonality of the purchase
      - is_first_purchase:       no purchase history
      - margin_rate:             (net total - cost) / net total
      - discount_rate:           line + global discounts / gross total
      - value_vs_history:        this purchase / the customer's mean purchase
      - log_prior_total_spend:   log(1 + historical spend)
      - frequency_trend_90_365:  purchases in the last 90 days vs the yearly pace
      - days_vs_usual_gap:       days since the last purchase / the usual gap
    """
    out = df.copy()
    out["month"] = out[date_column].dt.month
    out["day_of_week"] = out[date_column].dt.dayofweek
    out["is_first_purchase"] = (out["prior_purchase_count"] == 0).astype(float)
    out["margin_rate"] = _ratio(out["Total Liquido"] - out["Custo"], out["Total Liquido"])
    out["discount_rate"] = _ratio(out["Total Desc_ Linha"] + out["Total Desc_ Global"], out["Total Bruto"])
    out["value_vs_history"] = _ratio(out["Total a Pagar"], out["prior_mean_purchase_value"])
    out["log_prior_total_spend"] = np.log1p(out["prior_total_spend"].clip(lower=0))
    out["frequency_trend_90_365"] = _ratio(out["purchase_count_90d"], out["purchase_count_365d"] / 4)
    out["days_vs_usual_gap"] = _ratio(out["days_since_previous_purchase"], out["prior_mean_gap_days"])
    return out


def prepare_purchases(raw: pd.DataFrame, clientes: pd.DataFrame, config: dict, training: bool) -> pd.DataFrame:
    """The same path for training, batch prediction and the client: clean -> join -> features."""
    df = clean_dataset(raw, config["diagnostics"])
    if training:
        df = drop_invalid_rows(df, config["data"])
    df = attach_clients(df, clientes, config["data"])
    return add_engineered_features(df, config["data"]["date_column"])


def feature_columns(df: pd.DataFrame, data_config: dict) -> tuple:
    """Numeric and categorical model inputs: everything except ids, the date, targets and drop_columns."""
    excluded = {data_config["id_column"], data_config["customer_column"], data_config["date_column"],
                *data_config["targets"].values(), *(data_config.get("drop_columns") or [])}
    candidates = [c for c in df.columns if c not in excluded]
    numeric = [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in candidates if c not in numeric]
    return numeric, categorical


def split_features_target(df: pd.DataFrame, data_config: dict, target: str = None):
    """
    Returns (X, y, numeric, categorical). X keeps the purchase date: the temporal CV needs it,
    and the preprocessor drops it, so it is never a model input.
    """
    numeric, categorical = feature_columns(df, data_config)
    X = df[[*numeric, *categorical, data_config["date_column"]]]
    y = df[target] if target else None
    return X, y, numeric, categorical


def split_dev_holdout(df: pd.DataFrame, date_column: str, fraction: float, gap_days: int):
    """
    Sets the most recent `fraction` of purchases aside, like test.csv is later than train.csv.
    Purchases within `gap_days` before the holdout are dropped from development: their
    targets look into the holdout period.
    """
    cutoff = df[date_column].quantile(1 - fraction)
    dev = df[df[date_column] < cutoff - pd.Timedelta(days=gap_days)]
    holdout = df[df[date_column] >= cutoff]
    return dev.reset_index(drop=True), holdout.reset_index(drop=True)


_SCALERS = {
    "none": lambda: "passthrough",
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
}


def build_preprocessor(numeric: list, categorical: list, preprocessing_config: dict) -> ColumnTransformer:
    """Imputation + scaling for numeric columns, imputation + one-hot for categorical ones."""
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy=preprocessing_config["numeric_imputer"],
                                 add_indicator=preprocessing_config.get("add_missing_indicator", True))),
        ("scale", _SCALERS[preprocessing_config["scaler"]]()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=preprocessing_config.get("onehot_min_frequency"),
                                 sparse_output=False)),
    ])
    # columns not listed (the purchase date) are dropped
    return ColumnTransformer(
        [("num", numeric_steps, numeric), ("cat", categorical_steps, categorical)],
        remainder="drop", verbose_feature_names_out=False,
    )
