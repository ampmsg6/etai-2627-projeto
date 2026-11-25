"""Model construction and complete preprocessing/model pipelines."""

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor, feature_columns


_MODELS = {
    "dummy": DummyClassifier,
}


def build_model(model_config: dict):
    """Create the model selected by its name and parameters."""
    model_type = model_config["type"]
    params = model_config.get("params") or {}
    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(_MODELS)}")
    return _MODELS[model_type](**params)


def build_pipeline(config: dict, X, model_config: dict | None = None) -> Pipeline:
    """Build the pipeline. Fitting happens later, inside each training fold."""
    if model_config is None:
        model_config = config.get("model") or {
            "type": "dummy",
            "params": {"strategy": "most_frequent"},
        }

    numeric, categorical, flags = feature_columns(X, config)
    preprocessor = build_preprocessor(config["preprocessing"], numeric, categorical, flags)
    model = build_model(model_config)
    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", model),
    ])
