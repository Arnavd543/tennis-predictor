# predictor/predictor_utils.py

import logging
import os
import random
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .features import (
    _GRAND_SLAM_SET,  # noqa: F401 (re-exported for backwards compat)
    _ROUND_IMP,       # noqa: F401 (re-exported for backwards compat)
    _SURFACE_MAP,     # noqa: F401 (re-exported for backwards compat)
    _feature_engineer_df,
    build_vector_from_snapshot,
    get_all_feature_columns,
)
from .ml_utils import load_processed_csv

logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(_HERE, 'models')
DATA_DIR = os.path.join(os.path.dirname(_HERE), 'data')

ENHANCED_ATP_MODEL_PATH = os.path.join(MODEL_DIR, 'enhanced_atp_model.pkl')
ENHANCED_WTA_MODEL_PATH = os.path.join(MODEL_DIR, 'enhanced_wta_model.pkl')


def _load_models() -> dict:
    models = {}
    for key, path in [('enhanced_atp', ENHANCED_ATP_MODEL_PATH),
                      ('enhanced_wta', ENHANCED_WTA_MODEL_PATH)]:
        try:
            models[key] = joblib.load(path)
        except Exception as e:
            models[key] = None
            logger.warning("Model %s not available: %s", key, e)
    return models


MODELS = _load_models()

# ── Snapshot cache ─────────────────────────────────────────────────────────────
_SNAPSHOT_CACHE: Dict[str, Optional[dict]] = {}


def _get_snapshot(tour: str) -> Optional[dict]:
    if tour not in _SNAPSHOT_CACHE:
        snap_path = os.path.join(DATA_DIR, f'player_snapshot_{tour}.pkl')
        try:
            _SNAPSHOT_CACHE[tour] = joblib.load(snap_path)
            logger.info("Loaded player snapshot for %s", tour)
        except Exception:
            _SNAPSHOT_CACHE[tour] = None
    return _SNAPSHOT_CACHE[tour]


def get_model_status() -> Dict[str, bool]:
    return {k: v is not None for k, v in MODELS.items()}


def _build_vector_from_snapshot(
    snap: dict,
    player_1: str, player_2: str,
    surface: str, tourney_date,
    tournament: str, round_name: str,
    player_1_rank, player_2_rank,
    odd1, odd2, pts1, pts2,
    best_of: int = 3,
    series: str = '',
) -> np.ndarray:
    """Delegate to single-source-of-truth snapshot vector builder in features.py."""
    return build_vector_from_snapshot(
        snap, player_1, player_2, surface, tourney_date,
        tournament, round_name, player_1_rank, player_2_rank,
        odd1, odd2, pts1, pts2, best_of=best_of, series=series,
    )


# ── Feature preparation ────────────────────────────────────────────────────────

def _prepare_enhanced_features(
    player_1, player_2, surface, tourney_date, tournament,
    round_name, player_1_rank, player_2_rank,
    odd1, odd2, pts1, pts2, best_of, series='', is_atp=True,
) -> np.ndarray:
    tour = 'atp' if is_atp else 'wta'
    # Normalise tourney_date to tz-naive so it can be compared against historical CSV dates
    _td = pd.Timestamp(tourney_date)
    if _td.tzinfo is not None:
        _td = _td.tz_convert(None)
    tourney_date = _td

    # Fast path: use precomputed player snapshot (O(1))
    snap = _get_snapshot(tour)
    if snap is not None:
        return _build_vector_from_snapshot(
            snap, player_1, player_2, surface, tourney_date,
            tournament, round_name, player_1_rank, player_2_rank,
            odd1, odd2, pts1, pts2, best_of, series=series,
        ).astype(np.float32)

    # Slow path: full CSV walk (used only when snapshot is unavailable)
    historical_df = load_processed_csv(tour)
    historical_df['Date'] = pd.to_datetime(historical_df['Date'], errors='coerce')
    historical_df = historical_df.dropna(subset=['Date'])

    # Fit frozen encoders on full historical_df before temporal filtering
    encoders = {
        'tournament_classes': LabelEncoder().fit(historical_df['Tournament'].astype(str)).classes_,
        'round_classes': LabelEncoder().fit(historical_df['Round'].astype(str)).classes_,
    }
    if is_atp and 'Series' in historical_df.columns:
        encoders['series_classes'] = LabelEncoder().fit(historical_df['Series'].astype(str)).classes_
    else:
        encoders['series_classes'] = np.array(['0'])

    historical_df = historical_df[historical_df['Date'] <= tourney_date].copy()
    historical_df['_is_query'] = False

    r1 = float(player_1_rank) if player_1_rank else 200.0
    r2 = float(player_2_rank) if player_2_rank else 200.0
    o1 = max(float(odd1) if odd1 else 1.5, 1.01)
    o2 = max(float(odd2) if odd2 else 1.5, 1.01)
    p1_pts = float(pts1) if pts1 else 0.0
    p2_pts = float(pts2) if pts2 else 0.0
    bo = int(best_of) if best_of else 3

    match_row: dict = {
        'Date':       tourney_date,
        'Player_1':   player_1,
        'Player_2':   player_2,
        'Winner':     player_1,
        'Rank_1':     r1,
        'Rank_2':     r2,
        'Surface':    surface,
        'Tournament': tournament,
        'Odd_1':      o1,
        'Odd_2':      o2,
        'Pts_1':      p1_pts,
        'Pts_2':      p2_pts,
        'Best of':    bo,
        'Round':      round_name,
        'Score':      '',
        'Comment':    '',
        'Location':   '',
        'Court':      '',
        '_is_query':  True,
    }
    if is_atp:
        match_row['Series'] = series if series else 'ATP250'

    combined_df = pd.concat([historical_df, pd.DataFrame([match_row])], ignore_index=True)
    engineered_df = _feature_engineer_df(combined_df, is_atp=is_atp, encoders=encoders)
    query_df = engineered_df.loc[engineered_df['_is_query'], get_all_feature_columns()].fillna(0)
    return query_df.values.astype(np.float32)


def _predict_winner(
    tour: str,
    player_1, player_2, surface, tourney_date, tournament,
    round_name, player_1_rank, player_2_rank,
    odd1, odd2, pts1, pts2, best_of=3, series='',
) -> Tuple[int, float, str]:
    model = MODELS.get(f'enhanced_{tour}')
    if model is not None:
        try:
            X = _prepare_enhanced_features(
                player_1, player_2, surface, tourney_date, tournament,
                round_name, player_1_rank, player_2_rank,
                odd1, odd2, pts1, pts2, best_of,
                series=series, is_atp=(tour == 'atp'),
            )
            proba = model.predict_proba(X)[0]
            return int(proba[1] > 0.5), float(max(proba) * 100), 'Enhanced'
        except Exception as e:
            logger.error("Enhanced %s prediction failed: %s", tour.upper(), e)
    return random.choice([0, 1]), 50.0, 'No Model Available'


def predict_atp_winner_with_confidence(
    player_1, player_2, surface, tourney_date, tournament,
    round_name, player_1_rank, player_2_rank,
    odd1, odd2, pts1, pts2, best_of=3, series='',
) -> Tuple[int, float, str]:
    return _predict_winner(
        'atp', player_1, player_2, surface, tourney_date, tournament,
        round_name, player_1_rank, player_2_rank, odd1, odd2, pts1, pts2, best_of, series,
    )


def predict_wta_winner_with_confidence(
    player_1, player_2, surface, tourney_date, tournament,
    round_name, player_1_rank, player_2_rank,
    odd1, odd2, pts1, pts2, best_of=3,
) -> Tuple[int, float, str]:
    return _predict_winner(
        'wta', player_1, player_2, surface, tourney_date, tournament,
        round_name, player_1_rank, player_2_rank, odd1, odd2, pts1, pts2, best_of,
    )
