"""
predictor/features.py — Feature engineering for tennis match prediction.

Contains all feature constants, the single-pass PlayerStateTracker, the shared
snapshot vector builder, and feature_engineer() / get_all_feature_columns().

NOTE: This module must NOT import from ml_utils.py to avoid circular imports.
"""
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ────────────────────────────────────────────────────────────────────────────────
# Constants (single source of truth, re-exported by predictor_utils.py)
# ────────────────────────────────────────────────────────────────────────────────
_GRAND_SLAMS = {'Australian Open', 'French Open', 'Wimbledon', 'US Open'}
_GRAND_SLAM_SET = _GRAND_SLAMS

_MASTERS_SET = {
    'BNP Paribas Open', 'Sony Ericsson Open', 'Monte Carlo Masters',
    'Mutua Madrid Open', "Internazionali BNL d'Italia", 'Rogers Masters',
    'Western & Southern Financial Group Masters', 'Shanghai Masters', 'BNP Paribas Masters',
}

_SURFACE_MAP = {'Clay': 0, 'Grass': 1, 'Hard': 2, 'Carpet': 3}

_ROUND_IMP = {
    # Names as they actually appear in the Kaggle CSVs
    'The Final': 5, 'Semifinals': 4, 'Quarterfinals': 3,
    '4th Round': 2, '3rd Round': 1, '2nd Round': 0, '1st Round': 0,
    'Round Robin': 0,
    # Legacy names (kept for any alternate datasets)
    'Final': 5, 'Semi': 4, 'Quarter': 3, 'R16': 2, 'R32': 1, 'R64': 0, 'R128': 0,
}

_SURFACES = ('Clay', 'Grass', 'Hard', 'Carpet')
_SERVE_METRICS = ('spw', 'fsp', 'ace_rate', 'bp_save', 'svc_hold')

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


# ────────────────────────────────────────────────────────────────────────────────
# Small Shared Helpers
# ────────────────────────────────────────────────────────────────────────────────

def _exp_weighted_form(record, alpha=0.3):
    """Exponentially weighted win rate — recent matches count more."""
    if not record:
        return 0.5
    weights = [alpha * (1 - alpha) ** i for i in range(len(record) - 1, -1, -1)]
    return sum(w * r for w, r in zip(weights, record)) / sum(weights)


def _form_30d(last_30_days, match_date: pd.Timestamp, empty_default: float = 0.0) -> float:
    cutoff = match_date - pd.Timedelta(days=30)
    recent = [r for r, d in last_30_days if d >= cutoff]
    return sum(recent) / len(recent) if recent else empty_default


def _rate(seq) -> float:
    return sum(seq) / max(len(seq), 1)


def get_ranking_tier(rank):
    """Convert ranking to tier."""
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
    return 'lower'


def get_clutch_weight(round_name, tournament):
    """Get weight multiplier for clutch situations."""
    base_weight = 1.3 if tournament in _GRAND_SLAMS else 1.0
    round_multipliers = {
        'The Final': 1.5, 'Final': 1.5,
        'Semifinals': 1.3, 'Semi': 1.3,
        'Quarterfinals': 1.2, 'Quarter': 1.2,
        '4th Round': 1.1, 'R16': 1.1,
        '3rd Round': 1.0, 'R32': 1.0,
    }
    return base_weight * round_multipliers.get(round_name, 1.0)


def analyze_set_score(score, winner, p1, p2):
    """Analyze individual match score for patterns including tiebreaks."""
    empty = {
        'sets_played': 2, 'comeback_win': False, 'dominant_win': False,
        'p1_tiebreaks_won': 0, 'p2_tiebreaks_won': 0, 'total_games': 0,
    }
    if pd.isna(score) or score == '':
        return empty

    sets = re.findall(r'(\d+)-(\d+)', str(score))
    if not sets:
        return empty

    sets_played = len(sets)
    winner_is_p1 = winner == p1
    total_games = sum(int(s[0]) + int(s[1]) for s in sets)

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
    comeback_win = len(sets) >= 2 and int(sets[0][0]) < int(sets[0][1])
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


def _enc_cat(classes: np.ndarray, value: str) -> int:
    """Reproduce LabelEncoder.transform for a single value (unseen -> 0)."""
    idx = np.searchsorted(classes, value)
    if idx < len(classes) and classes[idx] == value:
        return int(idx)
    return 0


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


def _compute_serve_arrays(df: pd.DataFrame):
    """Vectorize per-match serve metrics if charted columns exist; else return None."""
    if 'p1_ace' not in df.columns:
        return None

    def _safe_div(num, den):
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(den > 0, num / den, np.nan)

    arrays = {}
    for prefix in ('p1', 'p2'):
        ace = pd.to_numeric(df.get(f'{prefix}_ace', 0), errors='coerce').fillna(0).to_numpy()
        svpt = pd.to_numeric(df.get(f'{prefix}_svpt', 0), errors='coerce').fillna(0).to_numpy()
        in1st = pd.to_numeric(df.get(f'{prefix}_1stIn', 0), errors='coerce').fillna(0).to_numpy()
        won1 = pd.to_numeric(df.get(f'{prefix}_1stWon', 0), errors='coerce').fillna(0).to_numpy()
        won2 = pd.to_numeric(df.get(f'{prefix}_2ndWon', 0), errors='coerce').fillna(0).to_numpy()
        svgms = pd.to_numeric(df.get(f'{prefix}_SvGms', 0), errors='coerce').fillna(0).to_numpy()
        bpsvd = pd.to_numeric(df.get(f'{prefix}_bpSaved', 0), errors='coerce').fillna(0).to_numpy()
        bpfcd = pd.to_numeric(df.get(f'{prefix}_bpFaced', 0), errors='coerce').fillna(0).to_numpy()

        arrays[(prefix, 'spw')] = _safe_div(won1 + won2, svpt)
        arrays[(prefix, 'fsp')] = _safe_div(in1st, svpt)
        arrays[(prefix, 'ace_rate')] = _safe_div(ace, svpt)
        arrays[(prefix, 'bp_save')] = _safe_div(bpsvd, bpfcd)
        arrays[(prefix, 'svc_hold')] = _safe_div(svgms - bpfcd + bpsvd, svgms)
    return arrays


# ────────────────────────────────────────────────────────────────────────────────
# Unified Single-Pass State Machine
# ────────────────────────────────────────────────────────────────────────────────

_SEQ_FEATURE_NAMES = (
    'elo_diff', 'surf_elo_diff', 'h2h_diff', 'surf_h2h_diff', 'rank_trend_diff',
    'streak_diff', 'form_diff_10', 'exp_form_diff', 'form_diff_30d',
    'surface_form_diff', 'tournament_form_diff', 'gs_form_diff',
    'tournament_elo_diff', 'round_elo_diff', 'opponent_tier_elo_diff',
    'recent_elo_diff', 'clutch_elo_diff',
    'deciding_set_diff', 'comeback_diff', 'dominant_diff',
    'tiebreak_rate_diff', 'recent_games_diff',
    'rest_advantage', 'transition_advantage',
    'spw_diff', 'rpw_diff', 'first_serve_pct_diff',
    'bp_save_rate_diff', 'ace_rate_diff', 'service_hold_diff',
)


class PlayerStateTracker:
    """
    Single-pass chronological state machine for all sequential tennis features.

    Used by both feature_engineer() (training / CSV fallback) and
    compute_player_snapshot._build_snapshot() (snapshot serialization) so
    training and inference share identical state transitions.
    """

    K = 20
    INIT = 1500

    def __init__(self):
        self.elo = defaultdict(lambda: self.INIT)
        self.surf_elo = defaultdict(lambda: self.INIT)
        self.tourney_elo = defaultdict(lambda: defaultdict(lambda: self.INIT))
        self.round_elo = defaultdict(lambda: defaultdict(lambda: self.INIT))
        self.tier_elo = defaultdict(lambda: defaultdict(lambda: self.INIT))
        self.recent_elo = defaultdict(lambda: self.INIT)
        self.clutch_elo = defaultdict(lambda: self.INIT)

        self.h2h = defaultdict(int)
        self.surf_h2h = defaultdict(int)

        self.streak = defaultdict(int)
        self.last_10 = defaultdict(lambda: deque(maxlen=10))
        self.last_30_days = defaultdict(deque)
        self.surf_form = defaultdict(lambda: defaultdict(lambda: deque(maxlen=20)))
        self.tourn_form = defaultdict(lambda: defaultdict(lambda: deque(maxlen=10)))
        self.gs_form = defaultdict(lambda: deque(maxlen=8))

        self.set_perf = defaultdict(lambda: {
            'deciding_sets': [],
            'comebacks': [],
            'dominant_wins': [],
            'tiebreaks_won': deque(maxlen=20),
            'tiebreaks_faced': deque(maxlen=20),
            'recent_games': deque(maxlen=5),
        })

        self.serve_roll = defaultdict(lambda: {m: deque(maxlen=10) for m in _SERVE_METRICS})
        self.rank_dates = defaultdict(list)
        self.rank_vals = defaultdict(list)
        self.last_date = {}
        self.last_surface = {}

    def _elo_update_pair(self, d1, k1, d2, k2, res1, k_mult=1.0):
        a, b = d1[k1], d2[k2]
        exp1 = 1 / (1 + 10 ** ((b - a) / 400))
        k = self.K * k_mult
        d1[k1] = a + k * (res1 - exp1)
        d2[k2] = b + k * ((1 - res1) - (1 - exp1))

    def _rank_at(self, player, target_date):
        dates = self.rank_dates[player]
        if not dates:
            return None
        idx = bisect_left(dates, target_date)
        return self.rank_vals[player][idx - 1] if idx > 0 else None

    def _prune_30d(self, player, match_date):
        q = self.last_30_days[player]
        while q and (match_date - q[0][1]).days > 30:
            q.popleft()
        return q

    def peek_form(self, p1, p2, surface, tournament, match_date):
        """Return pre-match individual & diff form values and prune 30d windows."""
        s1 = self.streak[p1]
        s2 = self.streak[p2]

        l10_1 = self.last_10[p1]
        l10_2 = self.last_10[p2]
        f10_1 = _rate(l10_1)
        f10_2 = _rate(l10_2)
        exp_1 = _exp_weighted_form(l10_1)
        exp_2 = _exp_weighted_form(l10_2)

        q1 = self._prune_30d(p1, match_date)
        q2 = self._prune_30d(p2, match_date)
        f30_1 = sum(w for w, _ in q1) / max(len(q1), 1)
        f30_2 = sum(w for w, _ in q2) / max(len(q2), 1)

        sf_1 = _rate(self.surf_form[p1][surface])
        sf_2 = _rate(self.surf_form[p2][surface])
        tf_1 = _rate(self.tourn_form[p1][tournament])
        tf_2 = _rate(self.tourn_form[p2][tournament])
        gf_1 = _rate(self.gs_form[p1])
        gf_2 = _rate(self.gs_form[p2])

        return (
            s1, s2, f10_1, f10_2, exp_1, exp_2, f30_1, f30_2,
            sf_1, sf_2, tf_1, tf_2, gf_1, gf_2,
        )

    def peek_sequential_features(self, p1, p2, surface, match_date, tournament,
                                 round_name, r1_raw, r2_raw):
        """Compute the 30 pre-match sequential features for one match."""
        elo_diff = self.elo[p1] - self.elo[p2]
        surf_elo_diff = self.surf_elo[(p1, surface)] - self.surf_elo[(p2, surface)]

        h2h_diff = self.h2h.get((p1, p2), 0) - self.h2h.get((p2, p1), 0)
        surf_h2h_diff = (
            self.surf_h2h.get((p1, p2, surface), 0)
            - self.surf_h2h.get((p2, p1, surface), 0)
        )

        target_date = match_date - pd.Timedelta(days=90)
        r1_90d = self._rank_at(p1, target_date)
        r2_90d = self._rank_at(p2, target_date)
        trend_p1 = (r1_90d - r1_raw) if (r1_90d is not None and not pd.isna(r1_raw)) else 0
        trend_p2 = (r2_90d - r2_raw) if (r2_90d is not None and not pd.isna(r2_raw)) else 0
        rank_trend_diff = trend_p1 - trend_p2

        (s1, s2, f10_1, f10_2, exp_1, exp_2, f30_1, f30_2,
         sf_1, sf_2, tf_1, tf_2, gf_1, gf_2) = self.peek_form(
            p1, p2, surface, tournament, match_date
        )

        p1_tier = get_ranking_tier(r2_raw)
        p2_tier = get_ranking_tier(r1_raw)
        tourn_elo_diff = self.tourney_elo[p1][tournament] - self.tourney_elo[p2][tournament]
        round_elo_diff = self.round_elo[p1][round_name] - self.round_elo[p2][round_name]
        tier_elo_diff = self.tier_elo[p1][p1_tier] - self.tier_elo[p2][p2_tier]
        recent_elo_diff = self.recent_elo[p1] - self.recent_elo[p2]
        clutch_elo_diff = self.clutch_elo[p1] - self.clutch_elo[p2]

        sp1 = self.set_perf[p1]
        sp2 = self.set_perf[p2]
        deciding_set_diff = _rate(sp1['deciding_sets']) - _rate(sp2['deciding_sets'])
        comeback_diff = _rate(sp1['comebacks']) - _rate(sp2['comebacks'])
        dominant_diff = _rate(sp1['dominant_wins']) - _rate(sp2['dominant_wins'])
        tb1_rate = sum(sp1['tiebreaks_won']) / max(len(sp1['tiebreaks_faced']), 1)
        tb2_rate = sum(sp2['tiebreaks_won']) / max(len(sp2['tiebreaks_faced']), 1)
        tiebreak_rate_diff = tb1_rate - tb2_rate
        recent_games_diff = _rate(sp1['recent_games']) - _rate(sp2['recent_games'])

        rest1 = (match_date - self.last_date[p1]).days if p1 in self.last_date else 7
        rest2 = (match_date - self.last_date[p2]).days if p2 in self.last_date else 7
        rest_advantage = rest1 - rest2

        trans1 = 1 if (p1 in self.last_surface and self.last_surface[p1] != surface) else 0
        trans2 = 1 if (p2 in self.last_surface and self.last_surface[p2] != surface) else 0
        transition_advantage = trans2 - trans1

        sr1 = self.serve_roll[p1]
        sr2 = self.serve_roll[p2]
        p1_spw, p2_spw = _rate(sr1['spw']), _rate(sr2['spw'])
        p1_fsp, p2_fsp = _rate(sr1['fsp']), _rate(sr2['fsp'])
        p1_bps, p2_bps = _rate(sr1['bp_save']), _rate(sr2['bp_save'])
        p1_ace, p2_ace = _rate(sr1['ace_rate']), _rate(sr2['ace_rate'])
        p1_svc, p2_svc = _rate(sr1['svc_hold']), _rate(sr2['svc_hold'])

        return (
            elo_diff, surf_elo_diff, h2h_diff, surf_h2h_diff, rank_trend_diff,
            s1 - s2, f10_1 - f10_2, exp_1 - exp_2, f30_1 - f30_2,
            sf_1 - sf_2, tf_1 - tf_2, gf_1 - gf_2,
            tourn_elo_diff, round_elo_diff, tier_elo_diff, recent_elo_diff, clutch_elo_diff,
            deciding_set_diff, comeback_diff, dominant_diff, tiebreak_rate_diff, recent_games_diff,
            rest_advantage, transition_advantage,
            p1_spw - p2_spw, p2_spw - p1_spw, p1_fsp - p2_fsp,
            p1_bps - p2_bps, p1_ace - p2_ace, p1_svc - p2_svc,
        )

    def step(self, p1, p2, winner, surface, match_date, tournament, round_name,
             score, r1_raw, r2_raw, serve_p1=None, serve_p2=None):
        """Update all player & matchup state after a completed match."""
        p1_won = winner == p1
        res1 = 1 if p1_won else 0

        # Basic & surface Elo
        self._elo_update_pair(self.elo, p1, self.elo, p2, res1)
        self._elo_update_pair(self.surf_elo, (p1, surface), self.surf_elo, (p2, surface), res1)

        # Advanced Elo
        p1_tier = get_ranking_tier(r2_raw)
        p2_tier = get_ranking_tier(r1_raw)
        clutch_w = get_clutch_weight(round_name, tournament)
        self._elo_update_pair(self.tourney_elo[p1], tournament, self.tourney_elo[p2], tournament, res1)
        self._elo_update_pair(self.round_elo[p1], round_name, self.round_elo[p2], round_name, res1)
        self._elo_update_pair(self.tier_elo[p1], p1_tier, self.tier_elo[p2], p2_tier, res1)
        self._elo_update_pair(self.recent_elo, p1, self.recent_elo, p2, res1, k_mult=1.5)
        self._elo_update_pair(self.clutch_elo, p1, self.clutch_elo, p2, res1, k_mult=clutch_w)

        # Form
        if p1_won:
            self.streak[p1] = max(0, self.streak[p1]) + 1
            self.streak[p2] = min(0, self.streak[p2]) - 1
        else:
            self.streak[p1] = min(0, self.streak[p1]) - 1
            self.streak[p2] = max(0, self.streak[p2]) + 1

        for p, won in ((p1, p1_won), (p2, not p1_won)):
            v = 1 if won else 0
            self.last_10[p].append(v)
            q30 = self.last_30_days[p]
            q30.append((v, match_date))
            while q30 and (match_date - q30[0][1]).days > 30:
                q30.popleft()
            self.surf_form[p][surface].append(v)
            self.tourn_form[p][tournament].append(v)
            if tournament in _GRAND_SLAMS:
                self.gs_form[p].append(v)

        # Set history
        si = analyze_set_score(score, winner, p1, p2)
        if si['sets_played'] >= 3:
            self.set_perf[p1]['deciding_sets'].append(1 if p1_won else 0)
            self.set_perf[p2]['deciding_sets'].append(0 if p1_won else 1)
        if si['comeback_win']:
            loser = p2 if winner == p1 else p1
            self.set_perf[winner]['comebacks'].append(1)
            self.set_perf[loser]['comebacks'].append(0)
        if si['dominant_win']:
            loser = p2 if winner == p1 else p1
            self.set_perf[winner]['dominant_wins'].append(1)
            self.set_perf[loser]['dominant_wins'].append(0)

        tb1, tb2 = si['p1_tiebreaks_won'], si['p2_tiebreaks_won']
        if tb1 + tb2 > 0:
            for player, tb, other_tb in ((p1, tb1, tb2), (p2, tb2, tb1)):
                self.set_perf[player]['tiebreaks_faced'].append(1)
                self.set_perf[player]['tiebreaks_won'].append(1 if tb > other_tb else 0)

        total_g = si['total_games']
        self.set_perf[p1]['recent_games'].append(total_g)
        self.set_perf[p2]['recent_games'].append(total_g)

        # Serve rolling stats
        for player, sdict in ((p1, serve_p1), (p2, serve_p2)):
            if sdict is None:
                continue
            sr = self.serve_roll[player]
            for m, v in sdict.items():
                if not np.isnan(v):
                    sr[m].append(float(v))

        # H2H
        loser = p2 if winner == p1 else p1
        self.h2h[(winner, loser)] += 1
        self.surf_h2h[(winner, loser, surface)] += 1

        # Rank history + metadata
        if not pd.isna(r1_raw):
            self.rank_dates[p1].append(match_date)
            self.rank_vals[p1].append(float(r1_raw))
        if not pd.isna(r2_raw):
            self.rank_dates[p2].append(match_date)
            self.rank_vals[p2].append(float(r2_raw))

        self.last_date[p1] = match_date
        self.last_date[p2] = match_date
        self.last_surface[p1] = surface
        self.last_surface[p2] = surface

    def process_dataframe(self, df: pd.DataFrame, collect_features: bool = False):
        """
        Walk a sorted DataFrame in a single pass, updating tracker state.
        If collect_features=True, returns a list of 30-tuples of pre-match features.
        """
        serve_arrays = _compute_serve_arrays(df)
        has_round = 'Round' in df.columns
        has_score = 'Score' in df.columns

        p1_list = df['Player_1'].tolist()
        p2_list = df['Player_2'].tolist()
        win_list = df['Winner'].tolist()
        surf_list = [str(s) for s in df['Surface'].tolist()] if 'Surface' in df.columns else [''] * len(df)
        tourn_list = [str(t) for t in df['Tournament'].tolist()] if 'Tournament' in df.columns else [''] * len(df)
        round_list = [str(r) for r in df['Round'].tolist()] if has_round else [''] * len(df)
        date_list = df['Date'].tolist()
        score_list = df['Score'].tolist() if has_score else [''] * len(df)
        r1_list = pd.to_numeric(df['Rank_1'], errors='coerce').tolist() if 'Rank_1' in df.columns else [np.nan] * len(df)
        r2_list = pd.to_numeric(df['Rank_2'], errors='coerce').tolist() if 'Rank_2' in df.columns else [np.nan] * len(df)

        collected = [] if collect_features else None
        for i in range(len(df)):
            p1 = p1_list[i]
            p2 = p2_list[i]
            surface = surf_list[i]
            tournament = tourn_list[i]
            round_name = round_list[i]
            match_date = date_list[i]
            r1_raw = r1_list[i]
            r2_raw = r2_list[i]

            if collect_features:
                collected.append(
                    self.peek_sequential_features(
                        p1, p2, surface, match_date, tournament, round_name, r1_raw, r2_raw
                    )
                )

            sp1 = sp2 = None
            if serve_arrays is not None:
                sp1 = {m: serve_arrays[('p1', m)][i] for m in _SERVE_METRICS}
                sp2 = {m: serve_arrays[('p2', m)][i] for m in _SERVE_METRICS}

            self.step(
                p1, p2, win_list[i], surface, match_date, tournament, round_name,
                score_list[i], r1_raw, r2_raw, serve_p1=sp1, serve_p2=sp2,
            )

        return collected

    def to_snapshot(self, encoders: dict, players=None) -> dict:
        """Serialize accumulated state into the exact snapshot dict schema."""
        if players is None:
            players = set(self.elo.keys()) | set(self.last_date.keys())

        player_state = {}
        for player in players:
            dates = self.rank_dates[player]
            vals = self.rank_vals[player]
            rank_trend = 0.0
            if dates:
                cutoff = dates[-1] - pd.Timedelta(days=90)
                idx = bisect_right(dates, cutoff)
                if idx > 0:
                    rank_trend = vals[idx - 1] - vals[-1]

            player_state[player] = {
                'elo': self.elo[player],
                'surf_elo': {s: self.surf_elo[(player, s)] for s in _SURFACES},
                'tourney_elo': dict(self.tourney_elo[player]),
                'round_elo': dict(self.round_elo[player]),
                'tier_elo': dict(self.tier_elo[player]),
                'recent_elo': self.recent_elo[player],
                'clutch_elo': self.clutch_elo[player],
                'streak': self.streak[player],
                'last_10': list(self.last_10[player]),
                'last_30_days': list(self.last_30_days[player]),
                'surf_form': {s: list(v) for s, v in self.surf_form[player].items()},
                'tourn_form': {t: list(v) for t, v in self.tourn_form[player].items()},
                'gs_form': list(self.gs_form[player]),
                'set_perf': {k: list(v) for k, v in self.set_perf[player].items()},
                'serve_roll': {
                    m: (float(np.nanmean(self.serve_roll[player][m]))
                        if self.serve_roll[player][m] else float('nan'))
                    for m in _SERVE_METRICS
                },
                'rank_trend': rank_trend,
                'last_date': self.last_date.get(player),
                'last_surface': self.last_surface.get(player, ''),
            }

        return {
            'players': player_state,
            'h2h': dict(self.h2h),
            'surf_h2h': dict(self.surf_h2h),
            'encoders': encoders,
        }


# ────────────────────────────────────────────────────────────────────────────────
# Single-Source-of-Truth Snapshot Vector Builder
# ────────────────────────────────────────────────────────────────────────────────

def build_vector_from_snapshot(
    snap: dict,
    player_1: str, player_2: str,
    surface: str, tourney_date,
    tournament: str, round_name: str,
    player_1_rank, player_2_rank,
    odd1, odd2, pts1, pts2,
    best_of: int = 3,
    series: str = '',
) -> np.ndarray:
    """
    Construct the 49-feature vector directly from a player snapshot dict.
    Uses neutral _DEFAULT_PLAYER_STATE defaults for any player not yet in the snapshot.
    """
    s1 = snap['players'].get(player_1) or _DEFAULT_PLAYER_STATE
    s2 = snap['players'].get(player_2) or _DEFAULT_PLAYER_STATE
    enc = snap['encoders']
    h2h_all = snap['h2h']
    sh2h_all = snap['surf_h2h']

    match_ts = pd.Timestamp(tourney_date)
    if match_ts.tzinfo is not None:
        match_ts = match_ts.tz_convert(None)

    series_enc = _enc_cat(enc['series_classes'], str(series) if series else '0')
    tournament_enc = _enc_cat(enc['tournament_classes'], str(tournament))
    round_enc = _enc_cat(enc['round_classes'], str(round_name))
    surface_enc = _SURFACE_MAP.get(surface, 4)

    r1 = float(player_1_rank) if player_1_rank else 200.0
    r2 = float(player_2_rank) if player_2_rank else 200.0
    o1 = max(float(odd1) if odd1 else 1.5, 1.01)
    o2 = max(float(odd2) if odd2 else 1.5, 1.01)
    p1_pts = float(pts1) if pts1 else 0.0
    p2_pts = float(pts2) if pts2 else 0.0

    elo_diff = s1['elo'] - s2['elo']
    surf_elo_diff = s1['surf_elo'].get(surface, 1500.0) - s2['surf_elo'].get(surface, 1500.0)
    h2h_val = h2h_all.get((player_1, player_2), 0) - h2h_all.get((player_2, player_1), 0)
    surf_h2h_val = (
        sh2h_all.get((player_1, player_2, surface), 0)
        - sh2h_all.get((player_2, player_1, surface), 0)
    )
    rank_trend_diff = s1.get('rank_trend', 0.0) - s2.get('rank_trend', 0.0)

    l10_1, l10_2 = s1['last_10'], s2['last_10']
    streak_diff = s1['streak'] - s2['streak']
    form_diff_10 = _rate(l10_1) - _rate(l10_2)
    exp_form_diff = _exp_weighted_form(l10_1) - _exp_weighted_form(l10_2)
    form_diff_30d = (
        _form_30d(s1['last_30_days'], match_ts, empty_default=0.5)
        - _form_30d(s2['last_30_days'], match_ts, empty_default=0.5)
    )
    surface_form_diff = (
        _rate(s1['surf_form'].get(surface, []))
        - _rate(s2['surf_form'].get(surface, []))
    )
    tournament_form_diff = (
        _rate(s1['tourn_form'].get(tournament, []))
        - _rate(s2['tourn_form'].get(tournament, []))
    )
    gs_form_diff = _rate(s1['gs_form']) - _rate(s2['gs_form'])

    tournament_elo_diff = s1['tourney_elo'].get(tournament, 1500.0) - s2['tourney_elo'].get(tournament, 1500.0)
    round_elo_diff = s1['round_elo'].get(round_name, 1500.0) - s2['round_elo'].get(round_name, 1500.0)
    opponent_tier_elo_diff = (
        s1['tier_elo'].get(get_ranking_tier(r2), 1500.0)
        - s2['tier_elo'].get(get_ranking_tier(r1), 1500.0)
    )
    recent_elo_diff = s1['recent_elo'] - s2['recent_elo']
    clutch_elo_diff = s1['clutch_elo'] - s2['clutch_elo']

    sp1, sp2 = s1['set_perf'], s2['set_perf']
    deciding_set_diff = _rate(sp1['deciding_sets']) - _rate(sp2['deciding_sets'])
    comeback_diff = _rate(sp1['comebacks']) - _rate(sp2['comebacks'])
    dominant_diff = _rate(sp1['dominant_wins']) - _rate(sp2['dominant_wins'])
    tb_rate1 = sum(sp1['tiebreaks_won']) / max(len(sp1['tiebreaks_faced']), 1)
    tb_rate2 = sum(sp2['tiebreaks_won']) / max(len(sp2['tiebreaks_faced']), 1)
    tiebreak_rate_diff = tb_rate1 - tb_rate2
    recent_games_diff = _rate(sp1['recent_games']) - _rate(sp2['recent_games'])

    market_confidence = abs(1.0 / o1 - 1.0 / o2)
    p1_fav = 1 if o1 < o2 else 0
    odds_spread = max(o1, o2) - min(o1, o2)
    rank_fav = 1 if r1 < r2 else 0
    market_rank_agree = 1 if p1_fav == rank_fav else 0
    market_surprise = abs(p1_fav - rank_fav)
    if r1 < r2 and o1 > o2:
        upset_potential = o1 / o2
    elif r2 < r1 and o2 > o1:
        upset_potential = o2 / o1
    else:
        upset_potential = 0.0

    is_grand_slam = 1 if tournament in _GRAND_SLAM_SET else 0
    is_masters = 1 if tournament in _MASTERS_SET else 0
    round_importance = _ROUND_IMP.get(round_name, 0)

    ld1, ld2 = s1.get('last_date'), s2.get('last_date')
    rest1 = (match_ts - ld1).days if ld1 is not None else 7
    rest2 = (match_ts - ld2).days if ld2 is not None else 7
    rest_advantage = rest1 - rest2

    ls1, ls2 = s1.get('last_surface', ''), s2.get('last_surface', '')
    trans1 = 1 if ls1 and ls1 != surface else 0
    trans2 = 1 if ls2 and ls2 != surface else 0
    transition_advantage = trans2 - trans1

    def _srv(player_state, metric):
        v = player_state.get('serve_roll', {}).get(metric, float('nan'))
        return 0.0 if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)

    p1_spw, p2_spw = _srv(s1, 'spw'), _srv(s2, 'spw')
    p1_fsp, p2_fsp = _srv(s1, 'fsp'), _srv(s2, 'fsp')
    p1_ace, p2_ace = _srv(s1, 'ace_rate'), _srv(s2, 'ace_rate')
    p1_bps, p2_bps = _srv(s1, 'bp_save'), _srv(s2, 'bp_save')
    p1_svc, p2_svc = _srv(s1, 'svc_hold'), _srv(s2, 'svc_hold')

    vec = np.array([
        r1 - r2, surface_enc, match_ts.year, match_ts.month,
        o1 - o2, p1_pts - p2_pts, float(best_of),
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
        p1_spw - p2_spw, p2_spw - p1_spw, p1_fsp - p2_fsp,
        p1_bps - p2_bps, p1_ace - p2_ace, p1_svc - p2_svc,
    ], dtype=np.float32)

    return vec.reshape(1, -1)


# ────────────────────────────────────────────────────────────────────────────────
# Thin Exported Helpers (preserved for tests and external callers)
# ────────────────────────────────────────────────────────────────────────────────

def add_form_features(df):
    """Compute form and momentum columns via PlayerStateTracker."""
    tracker = PlayerStateTracker()
    cols = {
        'p1_current_streak': [], 'p2_current_streak': [],
        'p1_form_last10': [], 'p2_form_last10': [],
        'p1_exp_form': [], 'p2_exp_form': [],
        'p1_form_30d': [], 'p2_form_30d': [],
        'p1_surface_form': [], 'p2_surface_form': [],
        'p1_tournament_form': [], 'p2_tournament_form': [],
        'p1_gs_form': [], 'p2_gs_form': [],
    }
    keys = list(cols.keys())
    for _, row in df.iterrows():
        p1, p2 = row['Player_1'], row['Player_2']
        surf, tourn, date = row['Surface'], row['Tournament'], row['Date']
        vals = tracker.peek_form(p1, p2, surf, tourn, date)
        for k, v in zip(keys, vals):
            cols[k].append(v)
        tracker.step(
            p1, p2, row['Winner'], surf, date, tourn,
            row.get('Round', ''), row.get('Score', ''),
            row.get('Rank_1', np.nan), row.get('Rank_2', np.nan),
        )

    for k, v in cols.items():
        df[k] = v
    df['streak_diff'] = df['p1_current_streak'] - df['p2_current_streak']
    df['form_diff_10'] = df['p1_form_last10'] - df['p2_form_last10']
    df['exp_form_diff'] = df['p1_exp_form'] - df['p2_exp_form']
    df['form_diff_30d'] = df['p1_form_30d'] - df['p2_form_30d']
    df['surface_form_diff'] = df['p1_surface_form'] - df['p2_surface_form']
    df['tournament_form_diff'] = df['p1_tournament_form'] - df['p2_tournament_form']
    df['gs_form_diff'] = df['p1_gs_form'] - df['p2_gs_form']
    return df


def add_rank_trend(df):
    """Compute 90-day ranking trend per player (positive = improving = rank number fell)."""
    tracker = PlayerStateTracker()
    trends = []
    for _, row in df.iterrows():
        p1, p2, date = row['Player_1'], row['Player_2'], row['Date']
        r1 = pd.to_numeric(row.get('Rank_1', None), errors='coerce')
        r2 = pd.to_numeric(row.get('Rank_2', None), errors='coerce')
        target = date - pd.Timedelta(days=90)
        r1_90d = tracker._rank_at(p1, target)
        r2_90d = tracker._rank_at(p2, target)
        t1 = (r1_90d - r1) if (r1_90d is not None and not pd.isna(r1)) else 0
        t2 = (r2_90d - r2) if (r2_90d is not None and not pd.isna(r2)) else 0
        trends.append(t1 - t2)
        if not pd.isna(r1):
            tracker.rank_dates[p1].append(date)
            tracker.rank_vals[p1].append(r1)
        if not pd.isna(r2):
            tracker.rank_dates[p2].append(date)
            tracker.rank_vals[p2].append(r2)
    df['rank_trend_diff'] = trends
    return df


# ────────────────────────────────────────────────────────────────────────────────
# Main Feature Engineering Entry-Points
# ────────────────────────────────────────────────────────────────────────────────

def _feature_engineer_df(df, is_atp=True, encoders=None):
    """Run single-pass PlayerStateTracker + vectorized static/market/encoding features."""
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']).sort_values('Date', kind='mergesort').reset_index(drop=True)

    # Single sequential pass for all 30 stateful features
    tracker = PlayerStateTracker()
    seq_rows = tracker.process_dataframe(df, collect_features=True)
    seq_df = pd.DataFrame(seq_rows, columns=_SEQ_FEATURE_NAMES, index=df.index)
    for col in _SEQ_FEATURE_NAMES:
        df[col] = seq_df[col]

    # Vectorized market features
    df['Odd_1'] = pd.to_numeric(df['Odd_1'], errors='coerce')
    df['Odd_2'] = pd.to_numeric(df['Odd_2'], errors='coerce')
    imp1 = 1 / df['Odd_1']
    imp2 = 1 / df['Odd_2']
    df['market_confidence'] = np.abs(imp1 - imp2)
    df['p1_favorite'] = (df['Odd_1'] < df['Odd_2']).astype(int)
    df['odds_spread'] = np.maximum(df['Odd_1'], df['Odd_2']) - np.minimum(df['Odd_1'], df['Odd_2'])

    df['Rank_1'] = pd.to_numeric(df['Rank_1'], errors='coerce').fillna(200)
    df['Rank_2'] = pd.to_numeric(df['Rank_2'], errors='coerce').fillna(200)
    rank_fav = (df['Rank_1'] < df['Rank_2']).astype(int)
    df['market_rank_agree'] = (df['p1_favorite'] == rank_fav).astype(int)
    df['market_surprise'] = np.abs(df['p1_favorite'] - rank_fav)

    df['upset_potential'] = 0.0
    m1 = (df['Rank_1'] < df['Rank_2']) & (df['Odd_1'] > df['Odd_2'])
    df.loc[m1, 'upset_potential'] = (df.loc[m1, 'Odd_1'] / df.loc[m1, 'Odd_2']).astype(float)
    m2 = (df['Rank_2'] < df['Rank_1']) & (df['Odd_2'] > df['Odd_1'])
    df.loc[m2, 'upset_potential'] = (df.loc[m2, 'Odd_2'] / df.loc[m2, 'Odd_1']).astype(float)

    # Vectorized context & basic features
    df['is_grand_slam'] = df['Tournament'].isin(_GRAND_SLAMS).astype(int)
    df['is_masters'] = df['Tournament'].isin(_MASTERS_SET).astype(int)
    df['round_importance'] = df['Round'].map(_ROUND_IMP).fillna(0)

    df['year'] = df['Date'].dt.year
    df['month'] = df['Date'].dt.month
    df['rank_diff'] = df['Rank_1'] - df['Rank_2']
    df['surface_enc'] = df['Surface'].map(lambda x: _SURFACE_MAP.get(x, 4))
    df['odd_diff'] = df['Odd_1'] - df['Odd_2']

    df['Pts_1'] = pd.to_numeric(df['Pts_1'], errors='coerce')
    df['Pts_2'] = pd.to_numeric(df['Pts_2'], errors='coerce')
    med1 = df['Pts_1'].median() if not df['Pts_1'].isna().all() else 1000
    med2 = df['Pts_2'].median() if not df['Pts_2'].isna().all() else 1000
    df['pts_diff'] = df['Pts_1'].fillna(med1) - df['Pts_2'].fillna(med2)
    df['best_of'] = pd.to_numeric(df['Best of'], errors='coerce').fillna(3).astype(int)

    if is_atp and 'Series' in df.columns:
        if encoders is not None and 'series_classes' in encoders:
            df['series_enc'] = _encode_with_classes(df['Series'], encoders['series_classes'])
        else:
            df['series_enc'] = LabelEncoder().fit_transform(df['Series'].astype(str))
    else:
        df['series_enc'] = 0

    if encoders is not None and 'tournament_classes' in encoders:
        df['tournament_enc'] = _encode_with_classes(df['Tournament'], encoders['tournament_classes'])
    else:
        df['tournament_enc'] = LabelEncoder().fit_transform(df['Tournament'].astype(str))

    if encoders is not None and 'round_classes' in encoders:
        df['round_enc'] = _encode_with_classes(df['Round'], encoders['round_classes'])
    else:
        df['round_enc'] = LabelEncoder().fit_transform(df['Round'].astype(str))

    df['player_1_win'] = (df['Winner'] == df['Player_1']).astype(int)
    return df


def feature_engineer(df, is_atp=True, return_dates=False, encoders=None):
    """
    Compute 49 features for match prediction.

    Returns:
        X: numpy array shape (n_samples, 49)
        y: binary target (1 if Player_1 won)
        dates: (only when return_dates=True) aligned Series of match Dates
    """
    df = _feature_engineer_df(df, is_atp=is_atp, encoders=encoders)
    feature_columns = get_all_feature_columns()
    df = df.dropna(subset=feature_columns + ['player_1_win'])

    X = df[feature_columns].fillna(0).values
    y = df['player_1_win'].values
    dates = df['Date'].reset_index(drop=True)

    if return_dates:
        return X, y, dates
    return X, y


def get_all_feature_columns():
    """Return ordered list of all 49 features used during training and inference."""
    return [
        # basic (15)
        'rank_diff', 'surface_enc', 'year', 'month',
        'odd_diff', 'pts_diff', 'best_of',
        'series_enc', 'tournament_enc', 'round_enc',
        'elo_diff', 'surf_elo_diff', 'h2h_diff',
        'surf_h2h_diff', 'rank_trend_diff',
        # form (7)
        'streak_diff', 'form_diff_10', 'exp_form_diff', 'form_diff_30d',
        'surface_form_diff', 'tournament_form_diff', 'gs_form_diff',
        # advanced elo (5)
        'tournament_elo_diff', 'round_elo_diff', 'opponent_tier_elo_diff',
        'recent_elo_diff', 'clutch_elo_diff',
        # set intelligence (5)
        'deciding_set_diff', 'comeback_diff', 'dominant_diff',
        'tiebreak_rate_diff', 'recent_games_diff',
        # market intelligence (6)
        'market_confidence', 'p1_favorite', 'odds_spread',
        'market_rank_agree', 'market_surprise', 'upset_potential',
        # tournament context (5)
        'is_grand_slam', 'is_masters', 'round_importance',
        'rest_advantage', 'transition_advantage',
        # serve/return stats (6)
        'spw_diff', 'rpw_diff', 'first_serve_pct_diff',
        'bp_save_rate_diff', 'ace_rate_diff', 'service_hold_diff',
    ]
