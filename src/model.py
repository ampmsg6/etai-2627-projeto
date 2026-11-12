"""
Model construction: the model alone (`build_model`) and preprocessing + model as one
estimator (`build_pipeline`). A feature-selection step goes between "prep" and "model".
"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.preprocessing import build_preprocessor

_CLASSIFIERS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "knn": KNeighborsClassifier,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "extra_trees": ExtraTreesClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "xgboost": XGBClassifier,
    "mlp": MLPClassifier,
}

_REGRESSORS = {
    "dummy": DummyRegressor,
    "ridge": Ridge,
    "knn": KNeighborsRegressor,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "extra_trees": ExtraTreesRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "xgboost": XGBRegressor,
    "mlp": MLPRegressor,
}

_NO_RANDOM_STATE = {"dummy", "knn", "ridge"}


def build_model(task: str, model_config: dict, seed: int):
    """The model named in config.yaml, with its params; models with randomness get the seed."""
    models = _CLASSIFIERS if task == "classification" else _REGRESSORS
    model_type = model_config["type"]
    if model_type not in models:
        raise ValueError(f"Unknown {task} model '{model_type}'. Options: {', '.join(models)}")
    params = dict(model_config.get("params") or {})
    if model_type not in _NO_RANDOM_STATE:
        params.setdefault("random_state", seed)
    return models[model_type](**params)


def build_pipeline(task: str, numeric: list, categorical: list, config: dict) -> Pipeline:
    """Preprocessing + model, so cross-validation re-fits both on the training rows of every fold."""
    task_config = config[task]
    model = build_model(task, task_config["model"], config["seed"])
    if task == "regression" and task_config.get("log_target"):
        # spend is very right-skewed: fit on log1p(spend), predict back in EUR
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([
        ("prep", build_preprocessor(numeric, categorical, config["preprocessing"])),
        ("model", model),
    ])
