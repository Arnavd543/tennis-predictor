"""
predictor/ml_utils.py — Lean core: paths, data loading, and WeightedEnsemble.

WeightedEnsemble MUST remain at module level in this file — trained model .pkl
files reference predictor.ml_utils.WeightedEnsemble and must load correctly.

Backward-compat re-exports keep all existing import statements working:
  from predictor.ml_utils import feature_engineer   # -> features.py
  from predictor.ml_utils import train_all_models   # -> training.py
"""
import os

import numpy as np
import joblib
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='xgboost')

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

# ────────────────────────────────────────────────────────────────────────────────
# Paths & Directories
# ────────────────────────────────────────────────────────────────────────────────
_HERE        = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
DATA_DIR     = os.path.join(PROJECT_ROOT, 'data')
MODEL_DIR    = os.path.join(_HERE, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)


# ────────────────────────────────────────────────────────────────────────────────
# Helper: Load the preprocessed CSV for ATP or WTA
# ────────────────────────────────────────────────────────────────────────────────
def load_processed_csv(tour):
    """Load processed CSV with error handling"""
    filename = f"{tour}_processed.csv"
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find {path}")
    return pd.read_csv(path, low_memory=False)


# ────────────────────────────────────────────────────────────────────────────────
# WeightedEnsemble — must stay at module level so pickle can deserialize it.
# Trained model .pkl files reference predictor.ml_utils.WeightedEnsemble.
# ────────────────────────────────────────────────────────────────────────────────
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


# ────────────────────────────────────────────────────────────────────────────────
# Backward-compat re-exports
# Code that imports from predictor.ml_utils will continue to work unchanged.
# ────────────────────────────────────────────────────────────────────────────────
from .features import feature_engineer, get_all_feature_columns  # noqa: E402, F401
from .training import train_all_models  # noqa: E402, F401


if __name__ == '__main__':
    train_all_models()
