"""Model construction and complete preprocessing/model pipelines."""
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from src.preprocessing import build_preprocessor, feature_columns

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
        "adaboost": adaboost_classifier,
        "random_forest": RandomForestClassifier
    },
    "regression": {
        "dummy": DummyRegressor,
        "adaboost": adaboost_regressor,
        "random_forest": RandomForestRegressor
    },
}


def build_model(model_config: dict, task: str):
    """Create the model selected by its name and parameters, for the given task."""
    if task not in _MODELS:
        raise ValueError(f"Unknown task: {task}. Options: {list(_MODELS)}")
    model_type = model_config["type"]
    params = model_config.get("params") or {}
    if model_type not in _MODELS[task]:
        raise ValueError(f"Unknown {task} model: {model_type}. Options: {list(_MODELS[task])}")
    return _MODELS[task][model_type](**params)


# preprocessing and model together, so each fold fits both on its own training rows
def build_pipeline(config: dict, X, task: str, model_config: dict | None = None) -> Pipeline:
    """Build the pipeline. Fitting happens later, inside each training fold."""
    if model_config is None:
        model_config = config["models"][task]

    numeric, categorical, flags = feature_columns(X, config)
    preprocessor = build_preprocessor(config["preprocessing"], numeric, categorical, flags)
    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", build_model(model_config, task)),
    ])