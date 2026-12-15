"""Models, feature selection and full pipelines."""

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier, AdaBoostRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.preprocessing import AnomalyScore, build_preprocessor, feature_columns


def adaboost_classifier(max_depth: int = 1, **params):
    """AdaBoost over decision trees of depth max_depth (1 = stumps, as in class)."""
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


def adaboost_regressor(max_depth: int = 3, **params):
    """AdaBoost over regression trees of depth max_depth."""
    return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=max_depth), **params)


# one dictionary per task, so a regression never gets a classifier by mistake
_MODELS = {
    "classification": {
        "dummy": DummyClassifier,
        "decision_tree": DecisionTreeClassifier,
        "logistic_regression": LogisticRegression,
        "adaboost": adaboost_classifier,
        "xgboost": XGBClassifier,
        "random_forest": RandomForestClassifier,
    },
    "regression": {
        "dummy": DummyRegressor,
        "decision_tree": DecisionTreeRegressor,
        "adaboost": adaboost_regressor,
        "xgboost": XGBRegressor,
        "random_forest": RandomForestRegressor,
    },
}


def build_model(model_config: dict, task: str):
    if task not in _MODELS:
        raise ValueError(f"Unknown task: {task}. Options: {list(_MODELS)}")
    model_type = model_config["type"]
    params = model_config.get("params") or {}
    if model_type not in _MODELS[task]:
        raise ValueError(f"Unknown {task} model: {model_type}. Options: {list(_MODELS[task])}")
    model = _MODELS[task][model_type](**params)
    # spend is right-skewed (skew 2.7): the model learns log(1 + spend) and predicts back in euros
    if model_config.get("target_transform") == "log1p":
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return model


class VoteSelector(SelectorMixin, BaseEstimator):
    """Keeps the features chosen by at least min_votes of three models (notebook 08_feature_selection)."""

    def __init__(self, task: str = "classification", min_votes: int = 2, random_state=None):
        self.task = task
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        # forest and boosting vote for above-average importance, the L1 model for non-zero weights
        if self.task == "classification":
            forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                            random_state=self.random_state, n_jobs=-1)
            booster = GradientBoostingClassifier(random_state=self.random_state)
            linear = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear")
        else:
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20,
                                           random_state=self.random_state, n_jobs=-1)
            booster = GradientBoostingRegressor(random_state=self.random_state)
            linear = Lasso(alpha=0.05)
            # the target is in euros; scaled so the same alpha means the same thing on every fold
            y = (y - np.mean(y)) / np.std(y)
        forest.fit(X, y)
        booster.fit(X, y)
        linear.fit(X, y)
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean())
                       + (np.abs(np.ravel(linear.coef_)) > 1e-8))
        self.support_ = self.votes_ >= self.min_votes
        return self

    def _get_support_mask(self):
        return self.support_


# preprocessing, selection and model together, so each fold fits all of them on its own training rows
def build_pipeline(config: dict, X, task: str, model_config: dict | None = None, memory=None) -> Pipeline:
    if model_config is None:
        model_config = config["models"][task]

    numeric, categorical, flags = feature_columns(X, config)
    steps = [("preprocessing", build_preprocessor(config["preprocessing"], numeric, categorical, flags))]
    # optional anomaly score, right after preprocessing, so feature selection can keep it or drop it
    anomaly = config["preprocessing"].get("anomaly", {})
    if anomaly.get("method", "none") != "none" and model_config["type"] != "dummy":
        steps.append(("anomaly", AnomalyScore(anomaly["method"], anomaly.get("n_neighbors", 20),
                                              anomaly.get("random_state"))))
    # the dummy ignores the features, so it gets no selection step
    selection = config.get("feature_selection", {})
    if selection.get("enabled", False) and model_config["type"] != "dummy":
        min_votes = selection["min_votes"][task]
        steps.append(("select", VoteSelector(task, min_votes, selection.get("random_state"))))
    steps.append(("model", build_model(model_config, task)))
    return Pipeline(steps, memory=memory)