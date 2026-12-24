# predictor/predictor_utils.py

import os
import logging
import random
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, Dict, Optional

from sklearn.preprocessing import LabelEncoder

from .ml_utils import load_processed_csv, feature_engineer
from .features import (
    _feature_engineer_df, get_all_feature_columns,
    get_ranking_tier, get_clutch_weight, _GRAND_SLAMS, _exp_weighted_form,
)

logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
_HERE     = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(_HERE, 'models')
DATA_DIR  = os.path.join(os.path.dirname(_HERE), 'data')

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


def reload_models() -> None:
    global MODELS, _SNAPSHOT_CACHE
    MODELS = _load_models()
    _SNAPSHOT_CACHE.clear()


# ── Snapshot-based O(1) inference ─────────────────────────────────────────────

_SURFACE_MAP = {'Clay': 0, 'Grass': 1, 'Hard': 2, 'Carpet': 3}

_GRAND_SLAM_SET = {'Australian Open', 'French Open', 'Wimbledon', 'US Open'}
_MASTERS_SET = {
    'BNP Paribas Open', 'Sony Ericsson Open', 'Monte Carlo Masters',
    'Mutua Madrid Open', "Internazionali BNL d'Italia", 'Rogers Masters',
    'Western & Southern Financial Group Masters', 'Shanghai Masters', 'BNP Paribas Masters',
}
_ROUND_IMP = {
    'The Final': 5, 'Semifinals': 4, 'Quarterfinals': 3,
    '4th Round': 2, '3rd Round': 1, '2nd Round': 0, '1st Round': 0,
    'Round Robin': 0, 'Final': 5, 'Semi': 4, 'Quarter': 3,
    'R16': 2, 'R32': 1, 'R64': 0, 'R128': 0,
}


def _enc_cat(classes: np.ndarray, value: str) -> int:
    """Reproduce LabelEncoder.transform for a single value."""
    idx = np.searchsorted(classes, value)
    if idx < len(classes) and classes[idx] == value:
        return int(idx)
    return 0


def _form_30d(last_30_days, match_date: pd.Timestamp) -> float:
    cutoff = match_date - pd.Timedelta(days=30)
    recent = [r for r, d in last_30_days if d >= cutoff]
    return sum(recent) / len(recent) if recent else 0.5


_DEFAULT_PLAYER_STATE = {
    'elo': 1500.0,
    'surf_elo': {},
    'tourney_elo': {},
    'round_elo': {},
    'tier_elo': {},
    'recent_elo': 1500.0,
    'clutch_elo': 1500.0,
    'streak': 0,
    'last_10': [],
    'last_30_days': [],
    'surf_form': {},
    'tourn_form': {},
    'gs_form': [],
    'set_perf': {
        'deciding_sets': [],
        'comebacks': [],
        'dominant_wins': [],
        'tiebreaks_won': [],
        'tiebreaks_faced': [],
        'recent_games': [],
    },
    'serve_roll': {},
    'rank_trend': 0.0,
    'last_date': None,
    'last_surface': '',
}


def _build_vector_from_snapshot(
    snap: dict,
    player_1: str, player_2: str,
    surface: str, tourney_date,
    tournament: str, round_name: str,
    player_1_rank, player_2_rank,
    odd1, odd2, pts1, pts2,
    best_of: int = 3,
    series: str = '',
) -> Optional[np.ndarray]:
    """
    Construct the 49-feature vector directly from the player snapshot.
    Uses neutral _DEFAULT_PLAYER_STATE defaults for any player not yet in the snapshot.
    """
    s1 = snap['players'].get(player_1)
    s2 = snap['players'].get(player_2)
    if s1 is None:
        s1 = _DEFAULT_PLAYER_STATE
    if s2 is None:
        s2 = _DEFAULT_PLAYER_STATE

    enc = snap['encoders']
    h2h_all  = snap['h2h']
    sh2h_all = snap['surf_h2h']

    match_ts = pd.Timestamp(tourney_date)
    if match_ts.tzinfo is not None:
        match_ts = match_ts.tz_convert(None)  # strip tz; snapshot dates are tz-naive

    # ── Categorical encodings ─────────────────────────────────────────────────
    series_enc     = _enc_cat(enc['series_classes'], str(series) if series else '0')
    tournament_enc = _enc_cat(enc['tournament_classes'], str(tournament))
    round_enc      = _enc_cat(enc['round_classes'], str(round_name))
    surface_enc    = _SURFACE_MAP.get(surface, 4)

    # ── Basic features ────────────────────────────────────────────────────────
    r1 = float(player_1_rank) if player_1_rank else 200.0
    r2 = float(player_2_rank) if player_2_rank else 200.0
    o1 = max(float(odd1) if odd1 else 1.5, 1.01)
    o2 = max(float(odd2) if odd2 else 1.5, 1.01)
    p1_pts = float(pts1) if pts1 else 0.0
    p2_pts = float(pts2) if pts2 else 0.0

    rank_diff = r1 - r2
    odd_diff  = o1 - o2
    pts_diff  = p1_pts - p2_pts

    elo_diff      = s1['elo'] - s2['elo']
    surf_elo_diff = s1['surf_elo'].get(surface, 1500.0) - s2['surf_elo'].get(surface, 1500.0)

    h2h_val      = h2h_all.get((player_1, player_2), 0) - h2h_all.get((player_2, player_1), 0)
    surf_h2h_val = (sh2h_all.get((player_1, player_2, surface), 0)
                    - sh2h_all.get((player_2, player_1, surface), 0))

    rank_trend_diff = s1.get('rank_trend', 0.0) - s2.get('rank_trend', 0.0)

    # ── Form features ─────────────────────────────────────────────────────────
    streak_diff = s1['streak'] - s2['streak']

    l10_1 = s1['last_10']
    l10_2 = s2['last_10']
    form_10_1 = sum(l10_1) / max(len(l10_1), 1)
    form_10_2 = sum(l10_2) / max(len(l10_2), 1)
    form_diff_10 = form_10_1 - form_10_2

    exp_form_diff = _exp_weighted_form(l10_1) - _exp_weighted_form(l10_2)

    form_diff_30d = _form_30d(s1['last_30_days'], match_ts) - _form_30d(s2['last_30_days'], match_ts)

    sf1 = s1['surf_form'].get(surface, [])
    sf2 = s2['surf_form'].get(surface, [])
    surface_form_diff = (sum(sf1) / max(len(sf1), 1)) - (sum(sf2) / max(len(sf2), 1))

    tf1 = s1['tourn_form'].get(tournament, [])
    tf2 = s2['tourn_form'].get(tournament, [])
    tournament_form_diff = (sum(tf1) / max(len(tf1), 1)) - (sum(tf2) / max(len(tf2), 1))

    gf1 = s1['gs_form']
    gf2 = s2['gs_form']
    gs_form_diff = (sum(gf1) / max(len(gf1), 1)) - (sum(gf2) / max(len(gf2), 1))

    # ── Advanced Elo ──────────────────────────────────────────────────────────
    te1 = s1['tourney_elo'].get(tournament, 1500.0)
    te2 = s2['tourney_elo'].get(tournament, 1500.0)
    tournament_elo_diff = te1 - te2

    re1 = s1['round_elo'].get(round_name, 1500.0)
    re2 = s2['round_elo'].get(round_name, 1500.0)
    round_elo_diff = re1 - re2

    opp_tier1 = get_ranking_tier(r2)  # p1's opponent tier = p2's tier
    opp_tier2 = get_ranking_tier(r1)  # p2's opponent tier = p1's tier
    ot1 = s1['tier_elo'].get(opp_tier1, 1500.0)
    ot2 = s2['tier_elo'].get(opp_tier2, 1500.0)
    opponent_tier_elo_diff = ot1 - ot2

    recent_elo_diff = s1['recent_elo'] - s2['recent_elo']
    clutch_elo_diff = s1['clutch_elo'] - s2['clutch_elo']

    # ── Set features ──────────────────────────────────────────────────────────
    def _rate(lst):
        return sum(lst) / max(len(lst), 1)

    sp1 = s1['set_perf']
    sp2 = s2['set_perf']
    deciding_set_diff  = _rate(sp1['deciding_sets'])  - _rate(sp2['deciding_sets'])
    comeback_diff      = _rate(sp1['comebacks'])       - _rate(sp2['comebacks'])
    dominant_diff      = _rate(sp1['dominant_wins'])   - _rate(sp2['dominant_wins'])

    tb_rate1 = sum(sp1['tiebreaks_won']) / max(len(sp1['tiebreaks_faced']), 1)
    tb_rate2 = sum(sp2['tiebreaks_won']) / max(len(sp2['tiebreaks_faced']), 1)
    tiebreak_rate_diff = tb_rate1 - tb_rate2

    rg1 = _rate(sp1['recent_games'])
    rg2 = _rate(sp2['recent_games'])
    recent_games_diff = rg1 - rg2

    # ── Market features ───────────────────────────────────────────────────────
    imp1 = 1.0 / o1
    imp2 = 1.0 / o2
    market_confidence = abs(imp1 - imp2)
    p1_fav    = 1 if o1 < o2 else 0
    odds_spread = max(o1, o2) - min(o1, o2)
    rank_fav  = 1 if r1 < r2 else 0
    market_rank_agree = 1 if p1_fav == rank_fav else 0
    market_surprise   = abs(p1_fav - rank_fav)
    if r1 < r2 and o1 > o2:
        upset_potential = o1 / o2
    elif r2 < r1 and o2 > o1:
        upset_potential = o2 / o1
    else:
        upset_potential = 0.0

    # ── Context features ──────────────────────────────────────────────────────
    is_grand_slam  = 1 if tournament in _GRAND_SLAM_SET else 0
    is_masters     = 1 if tournament in _MASTERS_SET else 0
    round_importance = _ROUND_IMP.get(round_name, 0)

    ld1 = s1.get('last_date')
    ld2 = s2.get('last_date')
    rest1 = (match_ts - ld1).days if ld1 is not None else 7
    rest2 = (match_ts - ld2).days if ld2 is not None else 7
    rest_advantage = rest1 - rest2

    ls1 = s1.get('last_surface', '')
    ls2 = s2.get('last_surface', '')
    trans1 = 1 if ls1 and ls1 != surface else 0
    trans2 = 1 if ls2 and ls2 != surface else 0
    transition_advantage = trans2 - trans1

    # ── Serve/return features (6) ─────────────────────────────────────────────
    # Rolling averages from snapshot; 0.0 when player has no charted match history
    def _srv(player_state, metric):
        v = player_state.get('serve_roll', {}).get(metric, float('nan'))
        return 0.0 if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)

    p1_spw  = _srv(s1, 'spw');      p2_spw  = _srv(s2, 'spw')
    p1_fsp  = _srv(s1, 'fsp');      p2_fsp  = _srv(s2, 'fsp')
    p1_ace  = _srv(s1, 'ace_rate'); p2_ace  = _srv(s2, 'ace_rate')
    p1_bps  = _srv(s1, 'bp_save');  p2_bps  = _srv(s2, 'bp_save')
    p1_svc  = _srv(s1, 'svc_hold'); p2_svc  = _srv(s2, 'svc_hold')

    spw_diff             = p1_spw - p2_spw
    rpw_diff             = p2_spw - p1_spw   # p1 return pts won ≈ 1 - opp's spw
    first_serve_pct_diff = p1_fsp - p2_fsp
    bp_save_rate_diff    = p1_bps - p2_bps
    ace_rate_diff        = p1_ace - p2_ace
    service_hold_diff    = p1_svc - p2_svc

    # ── Assemble vector (must match get_all_feature_columns() order) ──────────
    # basic (15): rank_diff, surface_enc, year, month, odd_diff, pts_diff, best_of,
    #             series_enc, tournament_enc, round_enc, elo_diff, surf_elo_diff,
    #             h2h_diff, surf_h2h_diff, rank_trend_diff
    # form (7):   streak_diff, form_diff_10, exp_form_diff, form_diff_30d,
    #             surface_form_diff, tournament_form_diff, gs_form_diff
    # adv_elo (5): tournament_elo_diff, round_elo_diff, opponent_tier_elo_diff,
    #              recent_elo_diff, clutch_elo_diff
    # set (5):    deciding_set_diff, comeback_diff, dominant_diff,
    #             tiebreak_rate_diff, recent_games_diff
    # market (6): market_confidence, p1_favorite, odds_spread,
    #             market_rank_agree, market_surprise, upset_potential
    # context (5): is_grand_slam, is_masters, round_importance,
    #              rest_advantage, transition_advantage
    # serve (6):  spw_diff, rpw_diff, first_serve_pct_diff,
    #             bp_save_rate_diff, ace_rate_diff, service_hold_diff
    vec = np.array([
        rank_diff, surface_enc, match_ts.year, match_ts.month,
        odd_diff, pts_diff, float(best_of),
        series_enc, tournament_enc, round_enc,
        elo_diff, surf_elo_diff, h2h_val, surf_h2h_val, rank_trend_diff,
        streak_diff, form_diff_10, exp_form_diff, form_diff_30d,
        surface_form_diff, tournament_form_diff, gs_form_diff,
        tournament_elo_diff, round_elo_diff, opponent_tier_elo_diff,
        recent_elo_diff, clutch_elo_diff,
        deciding_set_diff, comeback_diff, dominant_diff,
        tiebreak_rate_diff, recent_games_diff,
        market_confidence, p1_fav, odds_spread,
        market_rank_agree, market_surprise, upset_potential,
        is_grand_slam, is_masters, round_importance,
        rest_advantage, transition_advantage,
        spw_diff, rpw_diff, first_serve_pct_diff,
        bp_save_rate_diff, ace_rate_diff, service_hold_diff,
    ], dtype=np.float32)

    return vec.reshape(1, -1)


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
        vec = _build_vector_from_snapshot(
            snap, player_1, player_2, surface, tourney_date,
            tournament, round_name, player_1_rank, player_2_rank,
            odd1, odd2, pts1, pts2, best_of, series=series,
        )
        if vec is not None:
            return vec.astype(np.float32)
        logger.warning(
            "Snapshot missing player(s) '%s' / '%s' — falling back to full CSV walk",
            player_1, player_2,
        )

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


def predict_atp_winner_with_confidence(
    player_1, player_2, surface, tourney_date, tournament,
    round_name, player_1_rank, player_2_rank,
    odd1, odd2, pts1, pts2, best_of=3, series='',
) -> Tuple[int, float, str]:
    model = MODELS.get('enhanced_atp')
    if model is not None:
        try:
            X = _prepare_enhanced_features(
                player_1, player_2, surface, tourney_date, tournament,
                round_name, player_1_rank, player_2_rank,
                odd1, odd2, pts1, pts2, best_of, series=series, is_atp=True,
            )
            proba = model.predict_proba(X)[0]
            return int(model.predict(X)[0]), float(max(proba) * 100), 'Enhanced'
        except Exception as e:
            logger.error("Enhanced ATP prediction failed: %s", e)
    return random.choice([0, 1]), 50.0, 'No Model Available'


def predict_wta_winner_with_confidence(
    player_1, player_2, surface, tourney_date, tournament,
    round_name, player_1_rank, player_2_rank,
    odd1, odd2, pts1, pts2, best_of=3,
) -> Tuple[int, float, str]:
    model = MODELS.get('enhanced_wta')
    if model is not None:
        try:
            X = _prepare_enhanced_features(
                player_1, player_2, surface, tourney_date, tournament,
                round_name, player_1_rank, player_2_rank,
                odd1, odd2, pts1, pts2, best_of, series='', is_atp=False,
            )
            proba = model.predict_proba(X)[0]
            return int(model.predict(X)[0]), float(max(proba) * 100), 'Enhanced'
        except Exception as e:
            logger.error("Enhanced WTA prediction failed: %s", e)
    return random.choice([0, 1]), 50.0, 'No Model Available'


if __name__ == '__main__':
    print("Tennis Predictor — model status:")
    for name, available in get_model_status().items():
        print(f"  {name}: {'OK' if available else 'missing'}")

    if MODELS.get('enhanced_atp'):
        result = predict_atp_winner_with_confidence(
            "Novak Djokovic", "Rafael Nadal", "Clay", datetime.now(),
            "French Open", "The Final", 1, 2, 1.5, 2.5, 2000, 1900, 5,
            series='Grand Slam',
        )
        print(f"\nTest ATP: winner={'P1' if result[0] else 'P2'}, "
              f"conf={result[1]:.1f}%, model={result[2]}")
