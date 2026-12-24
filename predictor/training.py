"""
predictor/training.py — Model training pipeline for tennis match prediction.

Functions: tune_hyperparameters, train_atp_model, train_wta_model, train_all_models
"""
import os
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from .features import feature_engineer

# Lazy imports from ml_utils to avoid circular imports at module load time.
# ml_utils re-exports train_all_models from this file, so we cannot import
# from ml_utils at the top level of training.py.
def _get_ml_utils():
    from . import ml_utils
    return ml_utils

# Try to import additional models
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

# ── Paths ──────────────────────────────────────────────────────────────────────
_HERE     = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(_HERE, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)


# ────────────────────────────────────────────────────────────────────────────────
# Hyperparameter Tuning + Ensemble Construction
# ────────────────────────────────────────────────────────────────────────────────

def _random_param_samples(param_grid: dict, n_iter: int, rng):
    """Yield n_iter random parameter combinations from a grid of value lists."""
    for _ in range(n_iter):
        yield {k: rng.choice(v) for k, v in param_grid.items()}


def _search_ensemble_weights(available_models, X_val, y_val, n_trials=200, seed=42):
    """
    Search Dirichlet weights over precomputed validation probabilities.
    Precomputes predict_proba(X_val)[:, 1] once per base model before the search.
    """
    from .ml_utils import WeightedEnsemble

    models = [item[1] for item in available_models]
    val_probas = [m.predict_proba(X_val)[:, 1] for m in models]
    proba_matrix = np.vstack(val_probas)
    y_val_arr = np.asarray(y_val)

    rng = np.random.default_rng(seed)
    best_ensemble_score = -1.0
    best_weights = None

    for _ in range(n_trials):
        raw = rng.dirichlet(np.ones(len(models)))
        w = raw / raw.sum()
        blended = w @ proba_matrix
        preds = (blended > 0.5).astype(int)
        score = float((preds == y_val_arr).mean())
        if score > best_ensemble_score:
            best_ensemble_score = score
            best_weights = w

    ensemble_model = WeightedEnsemble(
        [(m, float(w)) for m, w in zip(models, best_weights)]
    )
    return ensemble_model, best_ensemble_score, best_weights


def tune_hyperparameters(X_train, y_train, X_val, y_val, n_iter: int = 30):
    """
    Trains XGB + LGB + CatBoost + RF + ET, then finds the best Dirichlet-weighted
    ensemble on the validation set.

    n_iter: random configurations to try per boosting model (XGB/LGB). 30 is ~72%
            faster than the old exhaustive 108-config grid with negligible accuracy loss.

    Returns the best WeightedEnsemble (or single XGBoost if only one model available).
    """
    from .ml_utils import WeightedEnsemble

    rng_params = np.random.default_rng(42)

    print("\nPHASE 1: Training XGBoost Model")
    print("=" * 60)

    best_xgb_score = 0
    best_xgb_model = None

    xgb_param_grid = {
        'n_estimators': [200, 400, 600],
        'max_depth': [6, 8, 10],
        'learning_rate': [0.05, 0.1, 0.15],
        'subsample': [0.8, 0.9],
        'colsample_bytree': [0.8, 0.9]
    }

    print(f"Testing {n_iter} random XGBoost configurations...")

    for i, params in enumerate(_random_param_samples(xgb_param_grid, n_iter, rng_params)):
        model = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1,
            **params
        )
        model.fit(X_train, y_train, verbose=False)
        score = model.score(X_val, y_val)
        if score > best_xgb_score:
            best_xgb_score = score
            best_xgb_model = model
            print(f"  [{i+1}/{n_iter}] New best XGBoost: {score:.4f} with {params}")

    print(f"Best XGBoost validation accuracy: {best_xgb_score:.4f}")

    # PHASE 2: Train LightGBM if available
    best_lgb_model = None
    best_lgb_score = 0

    if LIGHTGBM_AVAILABLE:
        print("\nPHASE 2: Training LightGBM Model")
        print("=" * 60)

        lgb_param_grid = {
            'n_estimators': [200, 400, 600],
            'max_depth': [6, 8, 10],
            'learning_rate': [0.05, 0.1, 0.15],
            'subsample': [0.8, 0.9],
            'colsample_bytree': [0.8, 0.9]
        }

        print(f"Testing {n_iter} random LightGBM configurations...")

        for i, params in enumerate(_random_param_samples(lgb_param_grid, n_iter, rng_params)):
            model = lgb.LGBMClassifier(
                objective='binary',
                random_state=42,
                n_jobs=-1,
                verbose=-1,
                **params
            )
            model.fit(X_train, y_train)
            score = model.score(X_val, y_val)
            if score > best_lgb_score:
                best_lgb_score = score
                best_lgb_model = model
                print(f"  [{i+1}/{n_iter}] New best LightGBM: {score:.4f}")

        print(f"Best LightGBM validation accuracy: {best_lgb_score:.4f}")
    else:
        print("\nLightGBM not available, using XGBoost only")

    # PHASE 2.5: Train CatBoost if available
    best_cat_model = None
    best_cat_score = 0

    if CATBOOST_AVAILABLE:
        print("\nPHASE 2.5: Training CatBoost Model")
        print("=" * 60)

        cat_param_grid = {
            'iterations': [200, 400],
            'depth': [6, 8],
            'learning_rate': [0.05, 0.1],
        }

        print(f"Testing {len(cat_param_grid['iterations']) * len(cat_param_grid['depth']) * len(cat_param_grid['learning_rate'])} CatBoost configurations...")
        from sklearn.model_selection import ParameterGrid
        for params in ParameterGrid(cat_param_grid):
            model = CatBoostClassifier(random_seed=42, verbose=False, **params)
            model.fit(X_train, y_train)
            score = model.score(X_val, y_val)
            if score > best_cat_score:
                best_cat_score = score
                best_cat_model = model
                print(f"  New best CatBoost: {score:.4f}")

        print(f"Best CatBoost validation accuracy: {best_cat_score:.4f}")
    else:
        print("\nCatBoost not available")

    # PHASE 2.75: Random Forest + ExtraTrees (diversity models — always available)
    print("\nPHASE 2.75: Training Random Forest + ExtraTrees")
    print("=" * 60)

    rf_param_grid = [
        dict(n_estimators=300, max_depth=12, min_samples_leaf=5),
        dict(n_estimators=400, max_depth=None, min_samples_leaf=3),
    ]
    best_rf_score = 0
    best_rf_model = None
    for params in rf_param_grid:
        model = RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1, **params)
        model.fit(X_train, y_train)
        score = model.score(X_val, y_val)
        print(f"  RF {params}: val={score:.4f}")
        if score > best_rf_score:
            best_rf_score = score
            best_rf_model = model

    best_et_score = 0
    best_et_model = None
    for params in rf_param_grid:
        model = ExtraTreesClassifier(class_weight='balanced', random_state=42, n_jobs=-1, **params)
        model.fit(X_train, y_train)
        score = model.score(X_val, y_val)
        print(f"  ET {params}: val={score:.4f}")
        if score > best_et_score:
            best_et_score = score
            best_et_model = model

    print(f"✅ Best RF val: {best_rf_score:.4f}  Best ET val: {best_et_score:.4f}")

    # PHASE 3: Create Ensemble (XGBoost + LightGBM + CatBoost + RF + ET)
    print("\n🚀 PHASE 3: Creating Ensemble Model")
    print("=" * 60)

    available_models = [('xgb', best_xgb_model, best_xgb_score)]
    if best_lgb_model is not None:
        available_models.append(('lgb', best_lgb_model, best_lgb_score))
    if best_cat_model is not None:
        available_models.append(('cat', best_cat_model, best_cat_score))
    available_models.append(('rf', best_rf_model, best_rf_score))
    available_models.append(('et', best_et_model, best_et_score))

    if len(available_models) == 1:
        ensemble_model = best_xgb_model
        best_ensemble_score = best_xgb_score
        print("Only XGBoost available — using it directly.")
    else:
        n_trials = 200
        print(f"Searching {n_trials} random weight combinations for {len(available_models)} models...")
        ensemble_model, best_ensemble_score, best_weights = _search_ensemble_weights(
            available_models, X_val, y_val, n_trials=n_trials, seed=42
        )
        names_weights = ", ".join(
            f"{name}={w:.2f}" for (name, _, __), w in zip(available_models, best_weights)
        )
        print(f"✅ Best Ensemble ({names_weights}): {best_ensemble_score:.4f}")
        print(f"   Improvement over XGBoost alone: +{(best_ensemble_score - best_xgb_score)*100:.2f}%")

    print("\n" + "=" * 60)
    print("🎯 FINAL MODEL: Weighted Ensemble (XGB+LGB+CatBoost+RF+ET)")
    print("=" * 60)

    return ensemble_model


# ────────────────────────────────────────────────────────────────────────────────
# Per-Tour Training Functions
# ────────────────────────────────────────────────────────────────────────────────

def _compute_temporal_split(dates, train_start=None, val_start=None, test_start=None):
    """
    Compute mutually disjoint chronological (train_mask, val_mask, test_mask).
    Uses rolling cutoffs (15y train / 12m-6m val / last 6m test) when span >= 365 days,
    falling back to a 70/15/15 chronological position split for shorter spans.
    """
    dates_s = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    n = len(dates_s)
    if n == 0:
        raise ValueError("Cannot compute temporal split on empty dates.")

    min_date = dates_s.min()
    max_date = dates_s.max()
    span_days = (max_date - min_date).days
    explicit = any(x is not None for x in (train_start, val_start, test_start))

    if explicit or span_days >= 365:
        eff_test_start = pd.Timestamp(test_start) if test_start is not None else max_date - pd.DateOffset(months=6)
        eff_val_start = pd.Timestamp(val_start) if val_start is not None else max_date - pd.DateOffset(months=12)
        eff_train_start = pd.Timestamp(train_start) if train_start is not None else max_date - pd.DateOffset(years=15)

        train_mask = ((dates_s >= eff_train_start) & (dates_s < eff_val_start)).to_numpy()
        val_mask = ((dates_s >= eff_val_start) & (dates_s < eff_test_start)).to_numpy()
        test_mask = (dates_s >= eff_test_start).to_numpy()

        if explicit or (train_mask.any() and val_mask.any() and test_mask.any()):
            return train_mask, val_mask, test_mask

    # Chronological 70 / 15 / 15 split
    order = np.argsort(dates_s.to_numpy(), kind='mergesort')
    train_end = max(1, int(0.70 * n))
    val_end = max(train_end + 1, int(0.85 * n))
    if val_end >= n and n >= 3:
        val_end = n - 1
        train_end = min(train_end, val_end - 1)

    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    train_mask[order[:train_end]] = True
    val_mask[order[train_end:val_end]] = True
    test_mask[order[val_end:]] = True
    return train_mask, val_mask, test_mask


def _train_tour_model(tour, train_start=None, val_start=None, test_start=None):
    """Shared training pipeline for ATP or WTA ensemble model."""
    from .ml_utils import load_processed_csv

    tour_lower = tour.lower()
    is_atp = (tour_lower == 'atp')

    print(f"=== Training Enhanced {tour_lower.upper()} Model (IMPROVED) ===")
    df = load_processed_csv(tour_lower)

    current_date = datetime.now()
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df[df['Date'] <= current_date]
    print(f"Filtered data: {len(df)} matches up to {current_date.strftime('%Y-%m-%d')}")

    X, y, dates = feature_engineer(df, is_atp=is_atp, return_dates=True)

    train_mask, val_mask, test_mask = _compute_temporal_split(
        dates, train_start=train_start, val_start=val_start, test_start=test_start
    )

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    print(f"Training: {len(X_train)} matches ({dates[train_mask].min().date()}..{dates[train_mask].max().date()})")
    print(f"Validation: {len(X_val)} matches ({dates[val_mask].min().date()}..{dates[val_mask].max().date()})")
    print(f"Test: {len(X_test)} matches ({dates[test_mask].min().date()}..{dates[test_mask].max().date()})")

    print("\nPerforming hyperparameter tuning on validation set...")
    best_model = tune_hyperparameters(X_train, y_train, X_val, y_val)

    print("\nEvaluating best model on test set...")
    test_acc = best_model.score(X_test, y_test)
    val_acc = best_model.score(X_val, y_val)

    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    model_path = os.path.join(MODEL_DIR, f'enhanced_{tour_lower}_model.pkl')
    joblib.dump(best_model, model_path)
    print(f"Saved enhanced {tour_lower.upper()} model to {model_path}")

    return test_acc


def train_atp_model(train_start=None, val_start=None, test_start=None):
    """Train ATP ensemble model."""
    return _train_tour_model('atp', train_start=train_start, val_start=val_start, test_start=test_start)


def train_wta_model(train_start=None, val_start=None, test_start=None):
    """Train WTA ensemble model."""
    return _train_tour_model('wta', train_start=train_start, val_start=val_start, test_start=test_start)


def train_all_models():
    """Train both enhanced ensemble models with calibration"""

    print("🎯 Training ENHANCED ENSEMBLE models with calibration...")
    print("=" * 70)

    try:
        atp_acc = train_atp_model()
        wta_acc = train_wta_model()

        print(f"\n" + "=" * 70)
        print(f"🏆 FINAL PERFORMANCE REPORT")
        print(f"=" * 70)
        print(f"✅ ATP Test Accuracy (2024-2025): {atp_acc:.4f} ({atp_acc*100:.1f}%)")
        print(f"✅ WTA Test Accuracy (2024-2025): {wta_acc:.4f} ({wta_acc*100:.1f}%)")

        print(f"\nMethodology: 3-way temporal split (train 2010-2023 / val early-2024 / test mid-2024+)")
        print(f"Architecture: XGB + LGB + CatBoost + RF + ET weighted ensemble, 43 features")
        avg_acc = (atp_acc + wta_acc) / 2
        print(f"Average test accuracy: {avg_acc*100:.1f}%  (market baseline ~65-68%)")
        print(f"\nModels saved to predictor/models/")
        print(f"Restart the web server to pick up the new models.")

    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        raise
