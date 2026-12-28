"""
predictor/ml_utils.py — Lean core: data loading and WeightedEnsemble.

WeightedEnsemble MUST remain at module level in this file — trained model .pkl
files reference predictor.ml_utils.WeightedEnsemble and must load correctly.
"""
import os

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')


def load_processed_csv(tour):
    """Load processed CSV with error handling."""
    path = os.path.join(DATA_DIR, f"{tour}_processed.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find {path}")
    return pd.read_csv(path, low_memory=False)


class WeightedEnsemble:
    def __init__(self, models_weights):
        self.models_weights = models_weights
        self.classes_ = np.array([0, 1])  # required by CalibratedClassifierCV
        self.is_fitted_ = True

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.is_fitted_ = True
        return self

    def predict_proba(self, X):
        total_w = sum(w for _, w in self.models_weights)
        result = None
        for model, w in self.models_weights:
            p = model.predict_proba(X) * (w / total_w)
            result = p if result is None else result + p
        return result

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)

    def score(self, X, y):
        return (self.predict(X) == y).mean()
