"""Cleaning and preprocessing."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder,
)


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

    # spending more in a year than in all time is impossible (55 rows with 1e9 or inflated values)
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
    return out.drop(columns=[c for c in drop_columns if c in out.columns])


def prepare_dataset(df: pd.DataFrame, clients: pd.DataFrame, config: dict, is_train: bool) -> pd.DataFrame:
    """Same steps for train, test and a new purchase; is_train adds the train-only ones."""
    eda, cleaning = config["eda"], config["cleaning"]
    out = df.copy()
    out[eda["date_column"]] = pd.to_datetime(out[eda["date_column"]], errors="coerce")

    if is_train:
        not_attributes = [eda["id_column"], eda["customer_column"], *config["targets"].values()]
        out = drop_empty_rows(out, not_attributes)
    out = clean_dataset(out, cleaning["validity_rules"], cleaning["drop_columns"])
    out = attach_clients(out, clients, config["clients"]["columns"])
    return add_features(out, eda["date_column"])


def regression_rows(y_clf: pd.Series, y_reg: pd.Series) -> pd.Series:
    """Rows the regression learns from: customers who returned and whose spend is known."""
    return (y_clf == 1) & y_reg.notna()


def attach_clients(df: pd.DataFrame, clients: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Adds the customer columns listed in config.yaml. Left join, so no purchase is lost."""
    # the other columns are empty (customer_type), almost one value per customer
    # (address, company_name) or about half missing with hundreds of values (street, city)
    return df.merge(clients[["customer_id"] + columns], on="customer_id", how="left")


def add_features(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    """New variables, known at the time of the purchase and computed from the row alone."""
    out = df.copy()
    dates = pd.to_datetime(out[date_column])

    # the missing history matches first purchases (Cramer's V up to 0.999)
    out["is_first_purchase"] = (out["prior_purchase_count"] == 0).astype(int)

    # customer_since_year is never later than the purchase year in the data
    out["customer_years"] = (dates.dt.year - out["customer_since_year"]).clip(lower=0)

    # current purchase: how much was discounted and how much the company kept
    discounts = out["Total Desc_ Linha"] + out["Total Desc_ Global"]
    out["discount_rate"] = _ratio(discounts, out["Total Bruto"])
    out["margin_rate"] = _ratio(out["Total Liquido"] - out["Custo"], out["Total Liquido"])

    # rhythm: purchases per year, and how late this purchase is compared with the usual gap
    out["purchases_per_year"] = _ratio(out["prior_purchase_count"], out["customer_tenure_days"] / 365)
    out["overdue_ratio"] = _ratio(out["days_since_previous_purchase"], out["prior_mean_gap_days"])

    # trend: share of the last year's purchases and spend that happened in the last 90 days
    out["count_share_90d"] = _ratio(out["purchase_count_90d"], out["purchase_count_365d"])
    out["spend_share_90d"] = _ratio(out["spend_90d"], out["spend_365d"])

    # value: this purchase against the usual one, and the mean purchase in the last year
    out["current_vs_mean"] = _ratio(out["Total a Pagar"], out["prior_mean_purchase_value"])
    out["mean_value_365d"] = _ratio(out["spend_365d"], out["purchase_count_365d"])

    return out


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """a / b, NaN when b is zero or missing (first purchases have no history)."""
    return numerator / denominator.where(denominator > 0)


def add_missingness_indicators(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Adds a <col>_was_missing flag for each listed column, before it is imputed."""
    out = df.copy()
    # first purchases have no history, so their gaps are always missing; is_first_purchase covers that
    has_history = out["prior_purchase_count"] > 0
    for col in columns:
        if col in out.columns:
            out[f"{col}_was_missing"] = (out[col].isna() & has_history).astype(int)
    return out


def split_features_target(df: pd.DataFrame, config: dict):
    """X and both targets (None when the data has no targets)."""
    prep = config["preprocessing"]
    clf, reg = config["targets"]["classification"], config["targets"]["regression"]

    df = add_missingness_indicators(df, prep["mnar_indicator_sources"])
    y_clf = df[clf] if clf in df.columns else None
    y_reg = df[reg] if reg in df.columns else None

    # spend_next_90d is never a feature; the date is only used to split by time
    not_features = set(prep["not_features"]) | {clf, reg}
    X = df[[c for c in df.columns if c not in not_features]]
    return X, y_clf, y_reg


def feature_columns(X: pd.DataFrame, config: dict) -> tuple[list, list, list]:
    """Numeric, categorical and missingness-flag columns of X."""
    categorical = [c for c in config["preprocessing"]["categorical_features"] if c in X.columns]
    flags = [c for c in X.columns if c.endswith("_was_missing")]
    numeric = [c for c in X.columns if c not in categorical and c not in flags]
    return numeric, categorical, flags


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Caps each column at quantiles learned on the training rows (notebook 12_outliers)."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

# rare categories are grouped and categories never seen in train don't crash anything
# (209 test rows have a commercial_zone that is not in train)
_ENCODERS = {
    "onehot": lambda cfg, seed: OneHotEncoder(min_frequency=cfg.get("rare_category_count", 10),
                                              handle_unknown="infrequent_if_exist", sparse_output=False),
    "ordinal": lambda cfg, seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    # cross-fitted: a training row's encoding never uses its own target
    "target": lambda cfg, seed: TargetEncoder(target_type="auto", random_state=seed),
}

# all of them learn from the feature columns only, never from the target
_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median"),
    "mean": lambda cfg, seed: SimpleImputer(strategy="mean"),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("n_neighbors", 5)),
    "iterative": lambda cfg, seed: IterativeImputer(max_iter=cfg.get("max_iter", 10), random_state=seed),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}


def build_preprocessor(prep: dict, numeric: list, categorical: list, flags: list) -> ColumnTransformer:
    """Outlier clipping, scaling, imputation and encoding, as set in config.yaml."""
    imputation = prep.get("imputation", {})
    seed = prep.get("random_state")
    for name, options in [("scaler", _SCALERS), ("encoder", _ENCODERS)]:
        if prep[name] not in options:
            raise ValueError(f"Unknown {name}: {prep[name]}. Options: {list(options)}")
    strategy = imputation.get("numeric_strategy", "median")
    if strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric_strategy: {strategy}. Options: {list(_NUMERIC_IMPUTERS)}")

    scaler = _SCALERS[prep["scaler"]]
    numeric_steps = []
    outliers = prep.get("outliers", {})
    if outliers.get("method", "none") == "clip":
        numeric_steps.append(("clip", QuantileClipper(outliers.get("lower", 0.01), outliers.get("upper", 0.99))))
    # scaled before imputing, so knn compares columns on one scale (scalers ignore NaN when fitting)
    numeric_steps.append(("scale", scaler() if callable(scaler) else scaler))
    numeric_steps.append(("impute", _NUMERIC_IMPUTERS[strategy](imputation, seed)))

    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("categorical_strategy", "constant"),
                                 fill_value=imputation.get("categorical_fill_value", "missing"))),
        ("encode", _ENCODERS[prep["encoder"]](prep, seed)),
    ])

    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        ("categorical", categorical_steps, categorical),
        ("indicators", "passthrough", flags),
    ])


class AnomalyScore(TransformerMixin, BaseEstimator):
    """Adds one column, anomaly_score: how unusual each purchase is compared with the training rows
    (higher = more unusual), as in notebook 12_outliers. Unusual purchases are real customers, so they are
    kept; the model gets the score as one more feature.

    isolation_forest: the theory's s(x), about 0.5 for ordinary rows and close to 1 for anomalies.
    lof: the Local Outlier Factor, about 1 for ordinary rows; distance-based, so it runs after scaling.
    Fitted on the training rows of each fold only, and it never looks at the target.
    """

    def __init__(self, method: str = "isolation_forest", n_neighbors: int = 20, random_state=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(random_state=self.random_state)
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof")
        self.detector_.fit(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None):
        """LOF scores its own training rows without counting each row as its own neighbour."""
        self.fit(X)
        if self.method == "lof":
            return np.column_stack([X, -self.detector_.negative_outlier_factor_])
        return self.transform(X)

    def transform(self, X):
        return np.column_stack([X, -self.detector_.score_samples(X)])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")