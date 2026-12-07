"""Model-agnostic explanations of a fitted pipeline: Kernel SHAP and LIME (theory lectures 16 and 17)."""

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.evaluate import positive_scores


class Encoder:
    """Turns the text columns into numbers and back, since SHAP and LIME only work on numbers.

    Missing numbers take the median of the model's training rows, as the pipeline's imputer does,
    and a missing category becomes one more code.
    """

    def __init__(self, training_rows: pd.DataFrame, categorical: list, other_rows: pd.DataFrame):
        self.columns = list(training_rows.columns)
        self.categorical = categorical
        self.medians = training_rows.drop(columns=categorical).median()
        both = pd.concat([training_rows, other_rows])
        self.categories = {c: list(both[c].dropna().unique()) for c in categorical}
        self.dtypes = training_rows[categorical].dtypes

    def encode(self, X: pd.DataFrame) -> np.ndarray:
        out = X.fillna(self.medians)
        for c in self.categorical:
            codes = pd.Index(self.categories[c]).get_indexer(X[c])
            out[c] = np.where(codes >= 0, codes, len(self.categories[c]))
        return out.astype(float).to_numpy()

    def decode(self, values: np.ndarray) -> pd.DataFrame:
        X = pd.DataFrame(values, columns=self.columns)
        for c in self.categorical:
            names = np.array(self.categories[c] + [np.nan], dtype=object)
            codes = np.clip(np.rint(X[c].to_numpy()).astype(int), 0, len(names) - 1)
            X[c] = pd.Series(names[codes], dtype=self.dtypes[c])
        return X


def prediction_function(model, task: str, encoder: Encoder):
    """The pipeline as a black box on encoded rows: probability of returning, or spend in euros."""
    if task == "classification":
        return lambda values: positive_scores(model, encoder.decode(values))
    return lambda values: model.predict(encoder.decode(values))


def kernel_shap(predict, background: np.ndarray, rows: np.ndarray, n_samples: int, seed: int):
    """Shapley values of each row, approximated by Kernel SHAP, and the base value (SHAP slides 35-46)."""
    np.random.seed(seed)   # the coalitions are sampled at random
    explainer = shap.KernelExplainer(predict, background)
    values = explainer.shap_values(rows, nsamples=n_samples, silent=True)
    return np.asarray(values), float(np.ravel(explainer.expected_value)[0])


def lime_explainer(training: np.ndarray, task: str, encoder: Encoder, seed: int) -> LimeTabularExplainer:
    """LIME on the original features (LIME slide 19), with the training rows to sample neighbours from."""
    index = {c: encoder.columns.index(c) for c in encoder.categorical}
    return LimeTabularExplainer(
        training, mode=task, feature_names=encoder.columns,
        categorical_features=list(index.values()),
        categorical_names={i: [str(v) for v in encoder.categories[c]] + ["missing"] for c, i in index.items()},
        discretize_continuous=True, random_state=seed)


def lime_explanation(explainer: LimeTabularExplainer, predict, task: str, row: np.ndarray, top: int):
    """Local linear model around one row, with the top features only (LIME slide 60)."""
    if task == "classification":
        def probabilities(values):
            p = predict(values)
            return np.column_stack([1 - p, p])
        return explainer.explain_instance(row, probabilities, num_features=top, labels=(1,))
    return explainer.explain_instance(row, predict, num_features=top)
