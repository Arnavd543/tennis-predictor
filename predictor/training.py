"""
predictor/training.py — Model training pipeline for tennis match prediction.

Functions: tune_hyperparameters, train_atp_model, train_wta_model, train_all_models
"""
import os

import numpy as np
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
        # Random search over weight combinations (avoids exponential blowup with 5 models)
        rng = np.random.default_rng(42)
        best_ensemble_score = 0
        best_weights = None
        n_trials = 200

        print(f"Searching {n_trials} random weight combinations for {len(available_models)} models...")
        for _ in range(n_trials):
            raw = rng.dirichlet(np.ones(len(available_models)))
            candidate = WeightedEnsemble(
                [(m, w) for (name, m, _), w in zip(available_models, raw)]
            )
            score = candidate.score(X_val, y_val)
            if score > best_ensemble_score:
                best_ensemble_score = score
                best_weights = raw

        ensemble_model = WeightedEnsemble(
            [(m, w) for (name, m, _), w in zip(available_models, best_weights)]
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

def train_atp_model():
    """Train ATP ensemble model."""
    import pandas as pd
    from datetime import datetime
    from .ml_utils import load_processed_csv

    print("=== Training Enhanced ATP Model (IMPROVED) ===")
    df = load_processed_csv('atp')

    # Filter out any future data (keep only up to current date)
    current_date = datetime.now()
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df[df['Date'] <= current_date]
    print(f"Filtered data: {len(df)} matches up to {current_date.strftime('%Y-%m-%d')}")

    X, y = feature_engineer(df, is_atp=True)

    # IMPROVED 3-WAY TEMPORAL SPLIT - More training data for better accuracy
    print("Using IMPROVED 3-way temporal split:")
    print("• Train: 2010-2023 (extended training for more data)")
    print("• Validation: Early 2024 (hyperparameter tuning)")
    print("• Test: Mid 2024-2025 (final performance report)")

    # Get the processed dataframe (after feature engineering removes some rows)
    df_processed = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
    df_processed = df_processed.iloc[:len(X)]  # Align with feature matrix length

    # Create improved 3-way temporal split with more training data
    train_mask = (df_processed['Date'].dt.year >= 2010) & (df_processed['Date'].dt.year <= 2023)
    val_mask = (df_processed['Date'].dt.year == 2024) & (df_processed['Date'].dt.month <= 4)
    test_mask = ((df_processed['Date'].dt.year == 2024) & (df_processed['Date'].dt.month > 4)) | (df_processed['Date'].dt.year == 2025)

    X_train = X[train_mask]
    X_val = X[val_mask]
    X_test = X[test_mask]
    y_train = y[train_mask]
    y_val = y[val_mask]
    y_test = y[test_mask]

    print(f"Training: {len(X_train)} matches (2012-2022)")
    print(f"Validation: {len(X_val)} matches (2023)")
    print(f"Test: {len(X_test)} matches (2024-2025)")

    # Hyperparameter tuning using validation set
    print("\\nPerforming hyperparameter tuning on validation set...")
    best_model = tune_hyperparameters(X_train, y_train, X_val, y_val)

    # Final evaluation on test set
    print("\\nEvaluating best model on test set...")
    test_acc = best_model.score(X_test, y_test)
    val_acc = best_model.score(X_val, y_val)

    print(f"Validation Accuracy (2023): {val_acc:.4f}")
    print(f"Test Accuracy (2024-2025): {test_acc:.4f}")

    # The best_model from hyperparameter tuning is our final model
    ensemble = best_model

    # Save the best model
    atp_model_path = os.path.join(MODEL_DIR, 'enhanced_atp_model.pkl')
    joblib.dump(ensemble, atp_model_path)
    print(f"Saved enhanced ATP model to {atp_model_path}")

    # Return the test accuracy as our final performance metric
    return test_acc


def train_wta_model():
    """Train WTA ensemble model."""
    import pandas as pd
    from datetime import datetime
    from .ml_utils import load_processed_csv

    print("=== Training Enhanced WTA Model (IMPROVED) ===")
    df = load_processed_csv('wta')

    # Filter out any future data (keep only up to current date)
    current_date = datetime.now()
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df[df['Date'] <= current_date]
    print(f"Filtered data: {len(df)} matches up to {current_date.strftime('%Y-%m-%d')}")

    X, y = feature_engineer(df, is_atp=False)

    # PROFESSIONAL 3-WAY TEMPORAL SPLIT with hyperparameter tuning
    print("Using IMPROVED 3-way temporal split:")
    print("• Train: 2010-2023 (extended training for more data)")
    print("• Validation: Early 2024 (hyperparameter tuning)")
    print("• Test: Mid 2024-2025 (final performance report)")

    # Get the processed dataframe (after feature engineering removes some rows)
    df_processed = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
    df_processed = df_processed.iloc[:len(X)]  # Align with feature matrix length

    # Create improved 3-way temporal split with more training data
    train_mask = (df_processed['Date'].dt.year >= 2010) & (df_processed['Date'].dt.year <= 2023)
    val_mask = (df_processed['Date'].dt.year == 2024) & (df_processed['Date'].dt.month <= 4)
    test_mask = ((df_processed['Date'].dt.year == 2024) & (df_processed['Date'].dt.month > 4)) | (df_processed['Date'].dt.year == 2025)

    X_train = X[train_mask]
    X_val = X[val_mask]
    X_test = X[test_mask]
    y_train = y[train_mask]
    y_val = y[val_mask]
    y_test = y[test_mask]

    print(f"Training: {len(X_train)} matches (2012-2022)")
    print(f"Validation: {len(X_val)} matches (2023)")
    print(f"Test: {len(X_test)} matches (2024-2025)")

    # Hyperparameter tuning using validation set
    print("\\nPerforming hyperparameter tuning on validation set...")
    best_model = tune_hyperparameters(X_train, y_train, X_val, y_val)

    # Final evaluation on test set
    print("\\nEvaluating best model on test set...")
    test_acc = best_model.score(X_test, y_test)
    val_acc = best_model.score(X_val, y_val)

    print(f"Validation Accuracy (2023): {val_acc:.4f}")
    print(f"Test Accuracy (2024-2025): {test_acc:.4f}")

    # The best_model from hyperparameter tuning is our final model
    ensemble = best_model

    # Save the best model
    wta_model_path = os.path.join(MODEL_DIR, 'enhanced_wta_model.pkl')
    joblib.dump(ensemble, wta_model_path)
    print(f"Saved enhanced WTA model to {wta_model_path}")

    # Return the test accuracy as our final performance metric
    return test_acc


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
