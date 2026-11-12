"""
Prediction with the saved models (never retrains), for batch prediction and the client.
Both answers are coherent: a customer predicted not to return gets a spend of 0.
"""
import numpy as np
import pandas as pd

from src.data import output_dir
from src.preprocessing import prepare_purchases
from src.results import load_model


def predict_purchases(raw: pd.DataFrame, clientes: pd.DataFrame, config: dict) -> pd.DataFrame:
    """One output row per input purchase, in the same order. Each row is predicted on its own."""
    models_dir = output_dir(config, "models_dir")
    classifier = load_model(models_dir, "classification")
    regressor = load_model(models_dir, "regression")
    df = prepare_purchases(raw, clientes, config, training=False)   # no row is ever dropped

    proba = classifier["pipeline"].predict_proba(df[classifier["features"]])[:, 1]
    will_return = (proba >= classifier["threshold"]).astype(int)
    spend_if_return = np.clip(regressor["pipeline"].predict(df[regressor["features"]]), 0, None)

    data_config = config["data"]
    targets = data_config["targets"]
    id_column = data_config["id_column"]
    return pd.DataFrame({
        id_column: df[id_column].to_numpy() if id_column in df else np.arange(len(df)),
        "probability": proba,
        targets["classification"]: will_return,
        "spend_if_return": spend_if_return,
        targets["regression"]: np.where(will_return == 1, spend_if_return, 0.0),
        "expected_spend": proba * spend_if_return,   # useful to rank customers by value
    })
