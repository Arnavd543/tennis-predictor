"""
predictor/features.py — Feature engineering for tennis match prediction.

Contains all feature constants, helper functions, and the main
feature_engineer() / get_all_feature_columns() entry-points.

NOTE: This module must NOT import from ml_utils.py to avoid circular imports.
"""
import os
import re
import warnings
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore', category=UserWarning, module='xgboost')

# ────────────────────────────────────────────────────────────────────────────────
# Constants
# ────────────────────────────────────────────────────────────────────────────────
_GRAND_SLAMS = {'Australian Open', 'French Open', 'Wimbledon', 'US Open'}


# ────────────────────────────────────────────────────────────────────────────────
# Form and Momentum Features
# ────────────────────────────────────────────────────────────────────────────────

def _exp_weighted_form(record, alpha=0.3):
    """Exponentially weighted win rate — recent matches count more."""
    if not record:
        return 0.5
    weights = [alpha * (1 - alpha) ** i for i in range(len(record) - 1, -1, -1)]
    return sum(w * r for w, r in zip(weights, record)) / sum(weights)


def add_form_features(df):
    """Add comprehensive form and momentum features."""

    # Initialize tracking dictionaries
    form_data = {
        'current_streak': defaultdict(int),
        'last_10_record': defaultdict(lambda: deque(maxlen=10)),
        'last_30_days': defaultdict(deque),
        'surface_form': defaultdict(lambda: defaultdict(lambda: deque(maxlen=20))),
        'tournament_form': defaultdict(lambda: defaultdict(lambda: deque(maxlen=10))),
        'gs_form': defaultdict(lambda: deque(maxlen=8)),
    }

    # Lists to store computed features
    p1_streaks, p2_streaks = [], []
    p1_form_10, p2_form_10 = [], []
    p1_form_30d, p2_form_30d = [], []
    p1_surface_form, p2_surface_form = [], []
    p1_tournament_form, p2_tournament_form = [], []
    p1_exp_form, p2_exp_form = [], []
    p1_gs_form, p2_gs_form = [], []

    # Process matches chronologically
    for idx, row in df.iterrows():
        p1, p2 = row['Player_1'], row['Player_2']
        winner = row['Winner']
        surface = row['Surface']
        tournament = row['Tournament']
        match_date = row['Date']

        # Record current form before updating
        p1_streaks.append(form_data['current_streak'][p1])
        p2_streaks.append(form_data['current_streak'][p2])

        p1_recent = form_data['last_10_record'][p1]
        p2_recent = form_data['last_10_record'][p2]
        p1_form_10.append(sum(p1_recent) / max(len(p1_recent), 1))
        p2_form_10.append(sum(p2_recent) / max(len(p2_recent), 1))

        # Exponentially weighted form (more recent = higher weight)
        p1_exp_form.append(_exp_weighted_form(p1_recent))
        p2_exp_form.append(_exp_weighted_form(p2_recent))

        q1 = form_data['last_30_days'][p1]
        while q1 and (match_date - q1[0][1]).days > 30:
            q1.popleft()
        p1_30d = [w for w, _ in q1]

        q2 = form_data['last_30_days'][p2]
        while q2 and (match_date - q2[0][1]).days > 30:
            q2.popleft()
        p2_30d = [w for w, _ in q2]

        p1_form_30d.append(sum(p1_30d) / max(len(p1_30d), 1))
        p2_form_30d.append(sum(p2_30d) / max(len(p2_30d), 1))

        p1_surf_matches = form_data['surface_form'][p1][surface]
        p2_surf_matches = form_data['surface_form'][p2][surface]
        p1_surface_form.append(sum(p1_surf_matches) / max(len(p1_surf_matches), 1))
        p2_surface_form.append(sum(p2_surf_matches) / max(len(p2_surf_matches), 1))

        p1_tourn_matches = form_data['tournament_form'][p1][tournament]
        p2_tourn_matches = form_data['tournament_form'][p2][tournament]
        p1_tournament_form.append(sum(p1_tourn_matches) / max(len(p1_tourn_matches), 1))
        p2_tournament_form.append(sum(p2_tourn_matches) / max(len(p2_tourn_matches), 1))

        # Grand Slam form
        p1_gs = form_data['gs_form'][p1]
        p2_gs = form_data['gs_form'][p2]
        p1_gs_form.append(sum(p1_gs) / max(len(p1_gs), 1))
        p2_gs_form.append(sum(p2_gs) / max(len(p2_gs), 1))

        # Update tracking after recording
        p1_won = winner == p1
        p2_won = winner == p2

        # Update streaks
        if p1_won:
            form_data['current_streak'][p1] = max(0, form_data['current_streak'][p1]) + 1
            form_data['current_streak'][p2] = min(0, form_data['current_streak'][p2]) - 1
        else:
            form_data['current_streak'][p1] = min(0, form_data['current_streak'][p1]) - 1
            form_data['current_streak'][p2] = max(0, form_data['current_streak'][p2]) + 1

        # Update records
        form_data['last_10_record'][p1].append(1 if p1_won else 0)
        form_data['last_10_record'][p2].append(1 if p2_won else 0)

        form_data['last_30_days'][p1].append((1 if p1_won else 0, match_date))
        form_data['last_30_days'][p2].append((1 if p2_won else 0, match_date))

        form_data['surface_form'][p1][surface].append(1 if p1_won else 0)
        form_data['surface_form'][p2][surface].append(1 if p2_won else 0)

        form_data['tournament_form'][p1][tournament].append(1 if p1_won else 0)
        form_data['tournament_form'][p2][tournament].append(1 if p2_won else 0)

        # Grand Slam form (keep last 8 GS matches)
        if tournament in _GRAND_SLAMS:
            form_data['gs_form'][p1].append(1 if p1_won else 0)
            form_data['gs_form'][p2].append(1 if p2_won else 0)

    # Add form features
    df['p1_current_streak'] = p1_streaks
    df['p2_current_streak'] = p2_streaks
    df['streak_diff'] = df['p1_current_streak'] - df['p2_current_streak']

    df['p1_form_last10'] = p1_form_10
    df['p2_form_last10'] = p2_form_10
    df['form_diff_10'] = df['p1_form_last10'] - df['p2_form_last10']

    df['p1_exp_form'] = p1_exp_form
    df['p2_exp_form'] = p2_exp_form
    df['exp_form_diff'] = df['p1_exp_form'] - df['p2_exp_form']

    df['p1_form_30d'] = p1_form_30d
    df['p2_form_30d'] = p2_form_30d
    df['form_diff_30d'] = df['p1_form_30d'] - df['p2_form_30d']

    df['p1_surface_form'] = p1_surface_form
    df['p2_surface_form'] = p2_surface_form
    df['surface_form_diff'] = df['p1_surface_form'] - df['p2_surface_form']

    df['p1_tournament_form'] = p1_tournament_form
    df['p2_tournament_form'] = p2_tournament_form
    df['tournament_form_diff'] = df['p1_tournament_form'] - df['p2_tournament_form']

    df['p1_gs_form'] = p1_gs_form
    df['p2_gs_form'] = p2_gs_form
    df['gs_form_diff'] = df['p1_gs_form'] - df['p2_gs_form']

    return df


def add_advanced_elo_features(df):
    """Add multiple Elo variants for different contexts"""

    # Initialize Elo dictionaries
    elos = {
        'tournament': defaultdict(lambda: 1500),
        'round': defaultdict(lambda: 1500),
        'opponent_tier': defaultdict(lambda: 1500),
        'recent': defaultdict(lambda: 1500),
        'clutch': defaultdict(lambda: 1500)
    }

    elo_features = {
        'tournament': {'p1': [], 'p2': []},
        'round': {'p1': [], 'p2': []},
        'opponent_tier': {'p1': [], 'p2': []},
        'recent': {'p1': [], 'p2': []},
        'clutch': {'p1': [], 'p2': []}
    }

    K = 20

    for idx, row in df.iterrows():
        p1, p2 = row['Player_1'], row['Player_2']
        winner = row['Winner']
        tournament = row['Tournament']
        round_name = row['Round']

        # Record pre-match Elos
        elo_features['tournament']['p1'].append(elos['tournament'][(p1, tournament)])
        elo_features['tournament']['p2'].append(elos['tournament'][(p2, tournament)])

        elo_features['round']['p1'].append(elos['round'][(p1, round_name)])
        elo_features['round']['p2'].append(elos['round'][(p2, round_name)])

        p1_tier = get_ranking_tier(row.get('Rank_2', 200))
        p2_tier = get_ranking_tier(row.get('Rank_1', 200))

        elo_features['opponent_tier']['p1'].append(elos['opponent_tier'][(p1, p1_tier)])
        elo_features['opponent_tier']['p2'].append(elos['opponent_tier'][(p2, p2_tier)])

        elo_features['recent']['p1'].append(elos['recent'][p1])
        elo_features['recent']['p2'].append(elos['recent'][p2])

        clutch_weight = get_clutch_weight(round_name, tournament)
        elo_features['clutch']['p1'].append(elos['clutch'][p1])
        elo_features['clutch']['p2'].append(elos['clutch'][p2])

        # Update Elos
        p1_won = winner == p1

        # Update all Elo variants
        for elo_type, elo_dict in elos.items():
            K_mult = 1.0
            if elo_type == 'tournament':
                key1, key2 = (p1, tournament), (p2, tournament)
            elif elo_type == 'round':
                key1, key2 = (p1, round_name), (p2, round_name)
            elif elo_type == 'opponent_tier':
                key1, key2 = (p1, p1_tier), (p2, p2_tier)
            elif elo_type == 'clutch':
                key1, key2 = p1, p2
                K_mult = clutch_weight
            else:  # recent
                key1, key2 = p1, p2
                K_mult = 1.5

            e1 = elo_dict[key1]
            e2 = elo_dict[key2]
            exp1 = 1 / (1 + 10 ** ((e2 - e1) / 400))

            k_factor = K * (K_mult if elo_type in ['clutch', 'recent'] else 1.0)

            elo_dict[key1] = e1 + k_factor * ((1 if p1_won else 0) - exp1)
            elo_dict[key2] = e2 + k_factor * ((0 if p1_won else 1) - (1 - exp1))

    # Add Elo differences
    df['tournament_elo_diff'] = np.array(elo_features['tournament']['p1']) - np.array(elo_features['tournament']['p2'])
    df['round_elo_diff'] = np.array(elo_features['round']['p1']) - np.array(elo_features['round']['p2'])
    df['opponent_tier_elo_diff'] = np.array(elo_features['opponent_tier']['p1']) - np.array(elo_features['opponent_tier']['p2'])
    df['recent_elo_diff'] = np.array(elo_features['recent']['p1']) - np.array(elo_features['recent']['p2'])
    df['clutch_elo_diff'] = np.array(elo_features['clutch']['p1']) - np.array(elo_features['clutch']['p2'])

    return df


def get_ranking_tier(rank):
    """Convert ranking to tier"""
    if pd.isna(rank) or rank > 200:
        return 'unranked'
    elif rank <= 10:
        return 'top10'
    elif rank <= 30:
        return 'top30'
    elif rank <= 50:
        return 'top50'
    elif rank <= 100:
        return 'top100'
    else:
        return 'lower'


def get_clutch_weight(round_name, tournament):
    """Get weight multiplier for clutch situations"""
    base_weight = 1.0

    if tournament in ['Australian Open', 'French Open', 'Wimbledon', 'US Open']:
        base_weight *= 1.3

    round_multipliers = {
        'The Final': 1.5, 'Final': 1.5,
        'Semifinals': 1.3, 'Semi': 1.3,
        'Quarterfinals': 1.2, 'Quarter': 1.2,
        '4th Round': 1.1, 'R16': 1.1,
        '3rd Round': 1.0, 'R32': 1.0,
    }

    return base_weight * round_multipliers.get(round_name, 1.0)


def add_set_intelligence(df):
    """Extract intelligence from set-by-set scores."""

    set_patterns = []
    for idx, row in df.iterrows():
        score = str(row.get('Score', ''))
        pattern = analyze_set_score(score, row['Winner'], row['Player_1'], row['Player_2'])
        set_patterns.append(pattern)

    patterns_df = pd.DataFrame(set_patterns)

    df['sets_played'] = patterns_df['sets_played']
    df['deciding_set'] = (df['sets_played'] >= 3).astype(int)
    df['straight_sets'] = (df['sets_played'] == 2).astype(int)
    df['comeback_win'] = patterns_df['comeback_win'].astype(int)
    df['dominant_win'] = patterns_df['dominant_win'].astype(int)
    df['p1_tiebreaks_won'] = patterns_df['p1_tiebreaks_won']
    df['p2_tiebreaks_won'] = patterns_df['p2_tiebreaks_won']
    df['total_games'] = patterns_df['total_games']

    # Add player-specific set performance (including tiebreak rates)
    df = add_player_set_history(df)

    return df


def analyze_set_score(score, winner, p1, p2):
    """Analyze individual match score for patterns including tiebreaks."""
    _empty = {'sets_played': 2, 'comeback_win': False, 'dominant_win': False,
              'p1_tiebreaks_won': 0, 'p2_tiebreaks_won': 0, 'total_games': 0}
    if pd.isna(score) or score == '':
        return _empty

    sets = re.findall(r'(\d+)-(\d+)', str(score))
    if not sets:
        return _empty

    sets_played = len(sets)
    winner_is_p1 = winner == p1

    # Total games played (fatigue proxy)
    total_games = sum(int(s[0]) + int(s[1]) for s in sets)

    # Tiebreaks: a set ending 7-6 was decided by tiebreak
    p1_tb = 0
    p2_tb = 0
    for s in sets:
        a, b = int(s[0]), int(s[1])
        if a == 7 and b == 6:
            if winner_is_p1:
                p1_tb += 1
            else:
                p2_tb += 1
        elif b == 7 and a == 6:
            if winner_is_p1:
                p2_tb += 1
            else:
                p1_tb += 1

    # Scores are always in Winner-Loser order (s[0] = winner games, s[1] = loser games)
    # Comeback: match winner lost the first set, then won the match
    comeback_win = len(sets) >= 2 and int(sets[0][0]) < int(sets[0][1])

    # Dominant win: straight sets with 4+ game margin
    won = sum(int(s[0]) for s in sets)
    lost = sum(int(s[1]) for s in sets)
    dominant_win = (sets_played == 2 and (won - lost) >= 4)

    return {
        'sets_played': sets_played,
        'comeback_win': comeback_win,
        'dominant_win': dominant_win,
        'p1_tiebreaks_won': p1_tb,
        'p2_tiebreaks_won': p2_tb,
        'total_games': total_games,
    }


def add_player_set_history(df):
    """Add player-specific set performance history including tiebreak rates."""

    set_performance = defaultdict(lambda: {
        'deciding_sets': [], 'comebacks': [], 'dominant_wins': [],
        'tiebreaks_won': [], 'tiebreaks_faced': [], 'recent_games': [],
    })

    p1_deciding_set_rate, p2_deciding_set_rate = [], []
    p1_comeback_rate, p2_comeback_rate = [], []
    p1_dominant_rate, p2_dominant_rate = [], []
    p1_tiebreak_rate, p2_tiebreak_rate = [], []
    p1_recent_games, p2_recent_games = [], []

    for idx, row in df.iterrows():
        p1, p2 = row['Player_1'], row['Player_2']
        winner = row['Winner']

        p1_perf = set_performance[p1]
        p2_perf = set_performance[p2]

        p1_deciding_set_rate.append(sum(p1_perf['deciding_sets']) / max(len(p1_perf['deciding_sets']), 1))
        p2_deciding_set_rate.append(sum(p2_perf['deciding_sets']) / max(len(p2_perf['deciding_sets']), 1))

        p1_comeback_rate.append(sum(p1_perf['comebacks']) / max(len(p1_perf['comebacks']), 1))
        p2_comeback_rate.append(sum(p2_perf['comebacks']) / max(len(p2_perf['comebacks']), 1))

        p1_dominant_rate.append(sum(p1_perf['dominant_wins']) / max(len(p1_perf['dominant_wins']), 1))
        p2_dominant_rate.append(sum(p2_perf['dominant_wins']) / max(len(p2_perf['dominant_wins']), 1))

        # Tiebreak win rate (tiebreaks won / tiebreaks faced)
        p1_tb_faced = len(p1_perf['tiebreaks_faced'])
        p2_tb_faced = len(p2_perf['tiebreaks_faced'])
        p1_tiebreak_rate.append(sum(p1_perf['tiebreaks_won']) / max(p1_tb_faced, 1))
        p2_tiebreak_rate.append(sum(p2_perf['tiebreaks_won']) / max(p2_tb_faced, 1))

        # Average total games in last 5 matches (fatigue proxy)
        p1_recent_games.append(sum(p1_perf['recent_games']) / max(len(p1_perf['recent_games']), 1))
        p2_recent_games.append(sum(p2_perf['recent_games']) / max(len(p2_perf['recent_games']), 1))

        # Update performance tracking
        if row['deciding_set']:
            p1_won_deciding = winner == p1
            set_performance[p1]['deciding_sets'].append(1 if p1_won_deciding else 0)
            set_performance[p2]['deciding_sets'].append(1 if not p1_won_deciding else 0)

        if row['comeback_win']:
            comeback_winner = winner
            set_performance[comeback_winner]['comebacks'].append(1)
            other_player = p2 if comeback_winner == p1 else p1
            set_performance[other_player]['comebacks'].append(0)

        if row['dominant_win']:
            dominant_winner = winner
            set_performance[dominant_winner]['dominant_wins'].append(1)
            other_player = p2 if dominant_winner == p1 else p1
            set_performance[other_player]['dominant_wins'].append(0)

        # Tiebreak tracking
        tb1 = row.get('p1_tiebreaks_won', 0)
        tb2 = row.get('p2_tiebreaks_won', 0)
        if tb1 + tb2 > 0:
            set_performance[p1]['tiebreaks_faced'].append(1)
            set_performance[p1]['tiebreaks_won'].append(1 if tb1 > tb2 else 0)
            set_performance[p2]['tiebreaks_faced'].append(1)
            set_performance[p2]['tiebreaks_won'].append(1 if tb2 > tb1 else 0)
            if len(set_performance[p1]['tiebreaks_faced']) > 20:
                set_performance[p1]['tiebreaks_faced'].pop(0)
                set_performance[p1]['tiebreaks_won'].pop(0)
            if len(set_performance[p2]['tiebreaks_faced']) > 20:
                set_performance[p2]['tiebreaks_faced'].pop(0)
                set_performance[p2]['tiebreaks_won'].pop(0)

        # Recent games tracking (last 5 matches)
        total_g = row.get('total_games', 0)
        set_performance[p1]['recent_games'].append(total_g)
        set_performance[p2]['recent_games'].append(total_g)
        if len(set_performance[p1]['recent_games']) > 5:
            set_performance[p1]['recent_games'].pop(0)
        if len(set_performance[p2]['recent_games']) > 5:
            set_performance[p2]['recent_games'].pop(0)

    df['p1_deciding_set_rate'] = p1_deciding_set_rate
    df['p2_deciding_set_rate'] = p2_deciding_set_rate
    df['deciding_set_diff'] = df['p1_deciding_set_rate'] - df['p2_deciding_set_rate']

    df['p1_comeback_rate'] = p1_comeback_rate
    df['p2_comeback_rate'] = p2_comeback_rate
    df['comeback_diff'] = df['p1_comeback_rate'] - df['p2_comeback_rate']

    df['p1_dominant_rate'] = p1_dominant_rate
    df['p2_dominant_rate'] = p2_dominant_rate
    df['dominant_diff'] = df['p1_dominant_rate'] - df['p2_dominant_rate']

    df['p1_tiebreak_rate'] = p1_tiebreak_rate
    df['p2_tiebreak_rate'] = p2_tiebreak_rate
    df['tiebreak_rate_diff'] = df['p1_tiebreak_rate'] - df['p2_tiebreak_rate']

    df['p1_recent_games'] = p1_recent_games
    df['p2_recent_games'] = p2_recent_games
    df['recent_games_diff'] = df['p1_recent_games'] - df['p2_recent_games']

    return df


def add_serve_rolling_features(df, window: int = 10):
    """
    Add rolling serve/return stat features from Sackmann data.

    Requires 'p1_ace', 'p1_svpt', etc. columns (added by download_and_preprocess
    when --sackmann flag is used). If those columns are absent, returns df unchanged.

    Adds 6 diff features (p1 - p2):
        spw_diff             — serve points won rate
        rpw_diff             — return points won rate (= opp's 1 - spw)
        first_serve_pct_diff — 1st-serve-in percentage
        bp_save_rate_diff    — break-point save rate
        ace_rate_diff        — ace rate per serve point
        service_hold_diff    — service-game hold rate

    To enable: uncomment the call in feature_engineer() and add these 6 names
    to get_all_feature_columns(); then retrain and rerun compute_player_snapshot.
    """
    _SERVE_OUT_COLS = [
        'spw_diff', 'rpw_diff', 'first_serve_pct_diff',
        'bp_save_rate_diff', 'ace_rate_diff', 'service_hold_diff',
    ]
    if 'p1_ace' not in df.columns:
        # No serve data — add zero-filled columns so feature_engineer() can select them
        for col in _SERVE_OUT_COLS:
            df[col] = 0.0
        return df

    def _safe_div(num, den):
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(den > 0, num / den, np.nan)

    for prefix in ('p1', 'p2'):
        ace   = pd.to_numeric(df.get(f'{prefix}_ace', 0), errors='coerce').fillna(0)
        svpt  = pd.to_numeric(df.get(f'{prefix}_svpt', 0), errors='coerce').fillna(0)
        in1st = pd.to_numeric(df.get(f'{prefix}_1stIn', 0), errors='coerce').fillna(0)
        won1  = pd.to_numeric(df.get(f'{prefix}_1stWon', 0), errors='coerce').fillna(0)
        won2  = pd.to_numeric(df.get(f'{prefix}_2ndWon', 0), errors='coerce').fillna(0)
        svgms = pd.to_numeric(df.get(f'{prefix}_SvGms', 0), errors='coerce').fillna(0)
        bpsvd = pd.to_numeric(df.get(f'{prefix}_bpSaved', 0), errors='coerce').fillna(0)
        bpfcd = pd.to_numeric(df.get(f'{prefix}_bpFaced', 0), errors='coerce').fillna(0)

        df[f'{prefix}_spw']       = _safe_div(won1 + won2, svpt)
        df[f'{prefix}_fsp']       = _safe_div(in1st, svpt)
        df[f'{prefix}_ace_rate']  = _safe_div(ace, svpt)
        df[f'{prefix}_bp_save']   = _safe_div(bpsvd, bpfcd)
        df[f'{prefix}_svc_hold']  = _safe_div(svgms - bpfcd + bpsvd, svgms)

    # Rolling averages per player (same iterrows pattern as other features)
    METRICS = ('spw', 'fsp', 'ace_rate', 'bp_save', 'svc_hold')
    history: dict = defaultdict(lambda: {m: [] for m in METRICS})

    p1_vals = {m: [] for m in METRICS}
    p2_vals = {m: [] for m in METRICS}

    for idx, row in df.iterrows():
        p1, p2 = row['Player_1'], row['Player_2']
        for m in METRICS:
            h1 = history[p1][m]
            h2 = history[p2][m]
            p1_vals[m].append(sum(h1) / max(len(h1), 1))
            p2_vals[m].append(sum(h2) / max(len(h2), 1))
            # Update with current match values
            v1 = row.get(f'p1_{m}', np.nan)
            v2 = row.get(f'p2_{m}', np.nan)
            if not (isinstance(v1, float) and np.isnan(v1)):
                h1.append(float(v1))
                if len(h1) > window:
                    h1.pop(0)
            if not (isinstance(v2, float) and np.isnan(v2)):
                h2.append(float(v2))
                if len(h2) > window:
                    h2.pop(0)

    name_map = {
        'spw': 'spw_diff',
        'fsp': 'first_serve_pct_diff',
        'ace_rate': 'ace_rate_diff',
        'bp_save': 'bp_save_rate_diff',
        'svc_hold': 'service_hold_diff',
    }
    for m, col in name_map.items():
        df[col] = np.array(p1_vals[m]) - np.array(p2_vals[m])

    # rpw_diff: p1's return pts won ≈ 1 - p2's serve pts won
    df['rpw_diff'] = np.array(p2_vals['spw']) - np.array(p1_vals['spw'])

    return df


def add_market_intelligence(df):
    """Extract intelligence from betting odds"""

    df['Odd_1'] = pd.to_numeric(df['Odd_1'], errors='coerce')
    df['Odd_2'] = pd.to_numeric(df['Odd_2'], errors='coerce')

    valid_odds = (df['Odd_1'] > 0) & (df['Odd_2'] > 0) & (df['Odd_1'] <= 50) & (df['Odd_2'] <= 50)

    df['implied_prob_1'] = 1 / df['Odd_1']
    df['implied_prob_2'] = 1 / df['Odd_2']
    df['market_edge'] = df['implied_prob_1'] + df['implied_prob_2'] - 1
    df['market_confidence'] = np.abs(df['implied_prob_1'] - df['implied_prob_2'])

    df['p1_favorite'] = (df['Odd_1'] < df['Odd_2']).astype(int)
    df['favorite_odds'] = np.minimum(df['Odd_1'], df['Odd_2'])
    df['underdog_odds'] = np.maximum(df['Odd_1'], df['Odd_2'])
    df['odds_spread'] = df['underdog_odds'] - df['favorite_odds']

    df['Rank_1'] = pd.to_numeric(df['Rank_1'], errors='coerce').fillna(200)
    df['Rank_2'] = pd.to_numeric(df['Rank_2'], errors='coerce').fillna(200)

    df['rank_favorite'] = (df['Rank_1'] < df['Rank_2']).astype(int)
    df['market_rank_agree'] = (df['p1_favorite'] == df['rank_favorite']).astype(int)
    df['market_surprise'] = np.abs(df['p1_favorite'] - df['rank_favorite'])

    # Upset potential
    df['upset_potential'] = 0.0  # Use float dtype
    upset_mask = (df['Rank_1'] < df['Rank_2']) & (df['Odd_1'] > df['Odd_2'])
    df.loc[upset_mask, 'upset_potential'] = (df.loc[upset_mask, 'Odd_1'] / df.loc[upset_mask, 'Odd_2']).astype(float)

    upset_mask2 = (df['Rank_2'] < df['Rank_1']) & (df['Odd_2'] > df['Odd_1'])
    df.loc[upset_mask2, 'upset_potential'] = (df.loc[upset_mask2, 'Odd_2'] / df.loc[upset_mask2, 'Odd_1']).astype(float)

    return df


def add_tournament_context(df):
    """Add tournament and scheduling context"""

    grand_slams = ['Australian Open', 'French Open', 'Wimbledon', 'US Open']
    masters_1000 = ['BNP Paribas Open', 'Sony Ericsson Open', 'Monte Carlo Masters',
                    'Mutua Madrid Open', 'Internazionali BNL d\'Italia', 'Rogers Masters',
                    'Western & Southern Financial Group Masters', 'Shanghai Masters', 'BNP Paribas Masters']

    df['is_grand_slam'] = df['Tournament'].isin(grand_slams).astype(int)
    df['is_masters'] = df['Tournament'].isin(masters_1000).astype(int)

    round_importance = {
        # Names as they actually appear in the Kaggle CSVs
        'The Final': 5, 'Semifinals': 4, 'Quarterfinals': 3,
        '4th Round': 2, '3rd Round': 1, '2nd Round': 0, '1st Round': 0,
        'Round Robin': 0,
        # Legacy names (kept for any alternate datasets)
        'Final': 5, 'Semi': 4, 'Quarter': 3, 'R16': 2, 'R32': 1, 'R64': 0, 'R128': 0,
    }
    df['round_importance'] = df['Round'].map(round_importance).fillna(0)

    df = add_rest_days(df)
    df = add_surface_transition(df)

    return df


def add_rest_days(df):
    """Calculate rest days since last match"""

    last_match = {}
    rest_days_p1 = []
    rest_days_p2 = []

    for idx, row in df.iterrows():
        p1, p2 = row['Player_1'], row['Player_2']
        match_date = row['Date']

        if p1 in last_match:
            rest_p1 = (match_date - last_match[p1]).days
        else:
            rest_p1 = 7

        if p2 in last_match:
            rest_p2 = (match_date - last_match[p2]).days
        else:
            rest_p2 = 7

        rest_days_p1.append(rest_p1)
        rest_days_p2.append(rest_p2)

        last_match[p1] = match_date
        last_match[p2] = match_date

    df['rest_days_p1'] = rest_days_p1
    df['rest_days_p2'] = rest_days_p2
    df['rest_advantage'] = df['rest_days_p1'] - df['rest_days_p2']

    return df


def add_surface_transition(df):
    """Track surface transitions"""

    last_surface = {}
    surface_transition_p1 = []
    surface_transition_p2 = []

    for idx, row in df.iterrows():
        p1, p2 = row['Player_1'], row['Player_2']
        current_surface = row['Surface']

        transition_p1 = 0
        transition_p2 = 0

        if p1 in last_surface and last_surface[p1] != current_surface:
            transition_p1 = 1
        if p2 in last_surface and last_surface[p2] != current_surface:
            transition_p2 = 1

        surface_transition_p1.append(transition_p1)
        surface_transition_p2.append(transition_p2)

        last_surface[p1] = current_surface
        last_surface[p2] = current_surface

    df['surface_transition_p1'] = surface_transition_p1
    df['surface_transition_p2'] = surface_transition_p2
    df['transition_advantage'] = df['surface_transition_p2'] - df['surface_transition_p1']

    return df


def add_rank_trend(df):
    """Compute 90-day ranking trend per player (positive = improving = rank number fell)."""
    from bisect import bisect_left

    rank_dates = defaultdict(list)  # player -> sorted list of dates
    rank_vals = defaultdict(list)   # player -> parallel list of ranks
    trend_p1_list = []
    trend_p2_list = []

    for _, row in df.iterrows():
        p1, p2 = row['Player_1'], row['Player_2']
        date = row['Date']
        r1 = pd.to_numeric(row.get('Rank_1', None), errors='coerce')
        r2 = pd.to_numeric(row.get('Rank_2', None), errors='coerce')
        target_date = date - pd.Timedelta(days=90)

        def _rank_at(player, t):
            dates = rank_dates[player]
            if not dates:
                return None
            idx = bisect_left(dates, t)
            return rank_vals[player][idx - 1] if idx > 0 else None

        r1_90d = _rank_at(p1, target_date)
        r2_90d = _rank_at(p2, target_date)
        trend_p1 = (r1_90d - r1) if (r1_90d is not None and not pd.isna(r1)) else 0
        trend_p2 = (r2_90d - r2) if (r2_90d is not None and not pd.isna(r2)) else 0
        trend_p1_list.append(trend_p1)
        trend_p2_list.append(trend_p2)

        if not pd.isna(r1):
            rank_dates[p1].append(date)
            rank_vals[p1].append(r1)
        if not pd.isna(r2):
            rank_dates[p2].append(date)
            rank_vals[p2].append(r2)

    df['rank_trend_diff'] = np.array(trend_p1_list) - np.array(trend_p2_list)
    return df


def _encode_with_classes(series, classes):
    """Encode a string series using sorted LabelEncoder classes (unseen -> 0)."""
    vals = series.astype(str).to_numpy(dtype=object)
    classes_arr = np.asarray(classes, dtype=object)
    if len(classes_arr) == 0:
        return np.zeros(len(vals), dtype=int)
    idx = np.searchsorted(classes_arr, vals)
    matched = (idx < len(classes_arr)) & (
        classes_arr[np.minimum(idx, len(classes_arr) - 1)] == vals
    )
    return np.where(matched, idx, 0).astype(int)


def add_basic_features(df, is_atp, encoders=None):
    """Add original basic features for compatibility."""

    df = compute_basic_elo(df)
    df = compute_basic_h2h(df)
    df = add_rank_trend(df)
    df = df.copy()

    # Year, month
    df['year'] = df['Date'].dt.year
    df['month'] = df['Date'].dt.month

    # Rank difference
    df['rank_diff'] = df['Rank_1'] - df['Rank_2']

    # Surface encoding
    surface_map = {'Clay': 0, 'Grass': 1, 'Hard': 2, 'Carpet': 3}
    df['surface_enc'] = df['Surface'].map(lambda x: surface_map.get(x, 4))

    # Odds difference
    df['odd_diff'] = df['Odd_1'] - df['Odd_2']

    # Points difference (better missing value handling)
    df['Pts_1'] = pd.to_numeric(df['Pts_1'], errors='coerce')
    df['Pts_2'] = pd.to_numeric(df['Pts_2'], errors='coerce')

    # Fill missing with median values to avoid zero variance
    median_pts1 = df['Pts_1'].median() if not df['Pts_1'].isna().all() else 1000
    median_pts2 = df['Pts_2'].median() if not df['Pts_2'].isna().all() else 1000
    df['Pts_1'] = df['Pts_1'].fillna(median_pts1)
    df['Pts_2'] = df['Pts_2'].fillna(median_pts2)
    df['pts_diff'] = df['Pts_1'] - df['Pts_2']

    # Best of
    df['best_of'] = pd.to_numeric(df['Best of'], errors='coerce').fillna(3).astype(int)

    # Series encoding
    if is_atp and 'Series' in df.columns:
        if encoders is not None and 'series_classes' in encoders:
            df['series_enc'] = _encode_with_classes(df['Series'], encoders['series_classes'])
        else:
            le_series = LabelEncoder()
            df['series_enc'] = le_series.fit_transform(df['Series'].astype(str))
    else:
        df['series_enc'] = 0

    # Tournament encoding
    if encoders is not None and 'tournament_classes' in encoders:
        df['tournament_enc'] = _encode_with_classes(df['Tournament'], encoders['tournament_classes'])
    else:
        le_tournament = LabelEncoder()
        df['tournament_enc'] = le_tournament.fit_transform(df['Tournament'].astype(str))

    # Round encoding
    if encoders is not None and 'round_classes' in encoders:
        df['round_enc'] = _encode_with_classes(df['Round'], encoders['round_classes'])
    else:
        le_round = LabelEncoder()
        df['round_enc'] = le_round.fit_transform(df['Round'].astype(str))

    # Target variable
    df['player_1_win'] = (df['Winner'] == df['Player_1']).astype(int)

    return df


def compute_basic_elo(df, K=20, initial_elo=1500):
    """Compute basic overall and surface Elo"""

    all_players = pd.unique(pd.concat([df['Player_1'], df['Player_2']]))
    elo_dict = {p: initial_elo for p in all_players}

    surfaces = ['Clay', 'Grass', 'Hard', 'Carpet']
    surf_elo_dict = {}
    for p in all_players:
        for s in surfaces:
            surf_elo_dict[(p, s)] = initial_elo

    elo_1_list = []
    elo_2_list = []
    surf_elo_1_list = []
    surf_elo_2_list = []

    for _, row in df.iterrows():
        p1, p2 = row['Player_1'], row['Player_2']
        winner = row['Winner']
        surface = row['Surface']

        # Record pre-match Elo
        e1 = elo_dict.get(p1, initial_elo)
        e2 = elo_dict.get(p2, initial_elo)
        elo_1_list.append(e1)
        elo_2_list.append(e2)

        se1 = surf_elo_dict.get((p1, surface), initial_elo)
        se2 = surf_elo_dict.get((p2, surface), initial_elo)
        surf_elo_1_list.append(se1)
        surf_elo_2_list.append(se2)

        # Update Elo
        exp1 = 1 / (1 + 10 ** ((e2 - e1) / 400))
        exp2 = 1 / (1 + 10 ** ((e1 - e2) / 400))

        res1 = 1 if winner == p1 else 0
        res2 = 1 - res1

        elo_dict[p1] = e1 + K * (res1 - exp1)
        elo_dict[p2] = e2 + K * (res2 - exp2)

        # Update surface Elo
        exp_se1 = 1 / (1 + 10 ** ((se2 - se1) / 400))
        exp_se2 = 1 / (1 + 10 ** ((se1 - se2) / 400))

        surf_elo_dict[(p1, surface)] = se1 + K * (res1 - exp_se1)
        surf_elo_dict[(p2, surface)] = se2 + K * (res2 - exp_se2)

    df['elo_1'] = elo_1_list
    df['elo_2'] = elo_2_list
    df['surf_elo_1'] = surf_elo_1_list
    df['surf_elo_2'] = surf_elo_2_list
    df['elo_diff'] = df['elo_1'] - df['elo_2']
    df['surf_elo_diff'] = df['surf_elo_1'] - df['surf_elo_2']

    return df


def compute_basic_h2h(df):
    """Compute overall and surface-specific head-to-head records."""

    h2h_dict = {}
    surf_h2h_dict = {}
    h2h_diff_list = []
    surf_h2h_diff_list = []

    for _, row in df.iterrows():
        p1, p2 = row['Player_1'], row['Player_2']
        winner = row['Winner']
        surface = row.get('Surface', '')

        h1 = h2h_dict.get((p1, p2), 0)
        h2 = h2h_dict.get((p2, p1), 0)
        h2h_diff_list.append(h1 - h2)

        sh1 = surf_h2h_dict.get((p1, p2, surface), 0)
        sh2 = surf_h2h_dict.get((p2, p1, surface), 0)
        surf_h2h_diff_list.append(sh1 - sh2)

        if winner == p1:
            h2h_dict[(p1, p2)] = h2h_dict.get((p1, p2), 0) + 1
            surf_h2h_dict[(p1, p2, surface)] = surf_h2h_dict.get((p1, p2, surface), 0) + 1
        else:
            h2h_dict[(p2, p1)] = h2h_dict.get((p2, p1), 0) + 1
            surf_h2h_dict[(p2, p1, surface)] = surf_h2h_dict.get((p2, p1, surface), 0) + 1

    df['h2h_diff'] = h2h_diff_list
    df['surf_h2h_diff'] = surf_h2h_diff_list
    return df


# ────────────────────────────────────────────────────────────────────────────────
# Main Feature Engineering Entry-Points
# ────────────────────────────────────────────────────────────────────────────────

def _feature_engineer_df(df, is_atp=True, encoders=None):
    """Run all feature engineering phases and return the enriched DataFrame."""
    print("Computing features...")

    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date'])
    df = df.sort_values('Date', kind='mergesort').reset_index(drop=True)

    # Phase 1: Add all advanced features
    print("1. Computing form and momentum features...")
    df = add_form_features(df)

    print("2. Computing advanced Elo systems...")
    df = add_advanced_elo_features(df)

    print("3. Extracting set-level intelligence...")
    df = add_set_intelligence(df)

    print("4. Computing market intelligence...")
    df = add_market_intelligence(df)

    print("5. Adding tournament context features...")
    df = add_tournament_context(df)

    print("5b. Adding serve/return rolling features...")
    df = add_serve_rolling_features(df)

    # Phase 2: Add basic features (for compatibility)
    print("6. Adding basic features...")
    df = add_basic_features(df, is_atp, encoders=encoders)

    return df


def feature_engineer(df, is_atp=True, return_dates=False, encoders=None):
    """
    Computes 49 advanced features for match prediction.

    Feature groups:
    - Basic (15): rank_diff, surface_enc, year, month, odds, Elo, H2H, etc.
    - Form (7): streaks, recent win rates, surface/tournament/GS form
    - Advanced Elo (5): tournament, round, opponent-tier, recent, clutch
    - Set intelligence (5): deciding-set rate, comeback/dominant rate, tiebreaks, fatigue
    - Market intelligence (6): confidence, favorites, upset potential
    - Tournament context (5): Grand Slam flag, rest days, surface transitions
    - Serve/return stats (6): spw, rpw, first serve %, bp save rate, ace rate, hold rate
      (populated from Match Charting Project data; ~6% ATP coverage, major matches only)

    Returns:
        X: numpy array shape (n_samples, 49)
        y: binary target (1 if Player_1 won)
        dates: (only when return_dates=True) aligned Series of match Dates
    """
    df = _feature_engineer_df(df, is_atp=is_atp, encoders=encoders)

    # Phase 3: Prepare final feature matrix
    feature_columns = get_all_feature_columns()

    # Clean and prepare
    df = df.dropna(subset=feature_columns + ['player_1_win'])

    X = df[feature_columns].fillna(0).values
    y = df['player_1_win'].values
    dates = df['Date'].reset_index(drop=True)

    print(f"Feature engineering complete: {X.shape[1]} features, {len(y)} samples")
    if return_dates:
        return X, y, dates
    return X, y


def get_all_feature_columns():
    """Return ordered list of all features used during training and inference."""

    basic_features = [
        'rank_diff', 'surface_enc', 'year', 'month',
        'odd_diff', 'pts_diff', 'best_of',
        'series_enc', 'tournament_enc', 'round_enc',
        'elo_diff', 'surf_elo_diff', 'h2h_diff',
        # New: surface-specific H2H and ranking trend
        'surf_h2h_diff', 'rank_trend_diff',
    ]

    form_features = [
        'streak_diff', 'form_diff_10', 'exp_form_diff', 'form_diff_30d',
        'surface_form_diff', 'tournament_form_diff', 'gs_form_diff',
    ]

    advanced_elo_features = [
        'tournament_elo_diff', 'round_elo_diff', 'opponent_tier_elo_diff',
        'recent_elo_diff', 'clutch_elo_diff'
    ]

    set_features = [
        # deciding_set, straight_sets, comeback_win, dominant_win removed:
        # they describe the current match score (unknown at prediction time) and
        # predictor_utils.py always injects a dummy score, creating train/inference skew.
        'deciding_set_diff', 'comeback_diff', 'dominant_diff',
        # New: tiebreak performance rate and fatigue proxy
        'tiebreak_rate_diff', 'recent_games_diff',
    ]

    market_features = [
        'market_confidence', 'p1_favorite', 'odds_spread',
        'market_rank_agree', 'market_surprise', 'upset_potential'
    ]

    context_features = [
        'is_grand_slam', 'is_masters', 'round_importance',
        'rest_advantage', 'transition_advantage'
    ]

    serve_features = [
        'spw_diff', 'rpw_diff', 'first_serve_pct_diff',
        'bp_save_rate_diff', 'ace_rate_diff', 'service_hold_diff',
    ]

    return (basic_features + form_features + advanced_elo_features +
            set_features + market_features + context_features + serve_features)
