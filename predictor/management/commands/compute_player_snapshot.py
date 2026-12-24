# predictor/management/commands/compute_player_snapshot.py
"""
Precompute per-player state from full match history and save to disk.

After running this command, _prepare_enhanced_features() in predictor_utils.py
will use the snapshot instead of re-walking 100K rows on every request,
dropping inference latency from ~2–5s to <200ms.

Run once after each retrain:
    python manage.py compute_player_snapshot
"""

import os
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from django.core.management.base import BaseCommand

from predictor.features import (
    _GRAND_SLAMS, get_ranking_tier, get_clutch_weight, analyze_set_score,
    _exp_weighted_form,
)
from predictor.ml_utils import load_processed_csv


def _build_snapshot(df: pd.DataFrame, is_atp: bool) -> dict:
    """
    Walk match history chronologically and capture each player's running state.

    The state mirrors feature_engineer() exactly (same K, same formula, same
    window sizes) so that snapshot-based inference produces identical features
    to the full CSV-walk path.
    """
    K = 20
    INIT = 1500
    SURFACES = ['Clay', 'Grass', 'Hard', 'Carpet']

    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)

    # ── Running state (mirrors features.py data structures) ──────────────────
    elo       = defaultdict(lambda: INIT)
    surf_elo  = defaultdict(lambda: INIT)
    adv_elo = {  # add_advanced_elo_features
        'tourney':  defaultdict(lambda: INIT),  # key: (player, tournament)
        'round_':   defaultdict(lambda: INIT),  # key: (player, round_name)
        'tier':     defaultdict(lambda: INIT),  # key: (player, opponent_tier)
        'recent':   defaultdict(lambda: INIT),  # key: player
        'clutch':   defaultdict(lambda: INIT),  # key: player
    }

    form_data = {  # add_form_features
        'streak':       defaultdict(int),
        'last_10':      defaultdict(list),
        'last_30_days': defaultdict(list),
        'surf_form':    defaultdict(lambda: defaultdict(list)),
        'tourn_form':   defaultdict(lambda: defaultdict(list)),
        'gs_form':      defaultdict(list),
    }

    set_perf = defaultdict(lambda: {  # add_player_set_history
        'deciding_sets': [], 'comebacks': [], 'dominant_wins': [],
        'tiebreaks_won': [], 'tiebreaks_faced': [], 'recent_games': [],
    })

    # Serve/return rolling stats (add_serve_rolling_features)
    # Metrics: spw (serve pts won %), fsp (1st serve %), ace_rate, bp_save, svc_hold
    _SERVE_METRICS = ('spw', 'fsp', 'ace_rate', 'bp_save', 'svc_hold')
    serve_roll = defaultdict(lambda: {m: [] for m in _SERVE_METRICS})

    h2h       = defaultdict(int)   # (winner, loser) → count
    surf_h2h  = defaultdict(int)   # (winner, loser, surface) → count

    rank_history = defaultdict(list)  # player → [(date, rank)]
    last_date    = {}
    last_surface = {}

    def _elo_update(d, k1, k2, res1, K_mult=1.0):
        a, b = d[k1], d[k2]
        exp = 1 / (1 + 10 ** ((b - a) / 400))
        k = K * K_mult
        d[k1] = a + k * (res1 - exp)
        d[k2] = b + k * ((1 - res1) - (1 - exp))

    for _, row in df.iterrows():
        p1 = row['Player_1']
        p2 = row['Player_2']
        winner = row['Winner']
        surface = str(row.get('Surface', ''))
        tournament = str(row.get('Tournament', ''))
        round_ = str(row.get('Round', ''))
        date = row['Date']
        score = row.get('Score', '')
        r1 = pd.to_numeric(row.get('Rank_1', None), errors='coerce')
        r2 = pd.to_numeric(row.get('Rank_2', None), errors='coerce')

        p1_won = winner == p1
        res1 = 1 if p1_won else 0

        # ── Basic Elo (compute_basic_elo) ─────────────────────────────────────
        _elo_update(elo, p1, p2, res1)
        _elo_update(surf_elo, (p1, surface), (p2, surface), res1)

        # ── Advanced Elo (add_advanced_elo_features) ──────────────────────────
        p1_opp_tier = get_ranking_tier(r2)  # tier of p1's opponent
        p2_opp_tier = get_ranking_tier(r1)  # tier of p2's opponent
        clutch_w = get_clutch_weight(round_, tournament)

        _elo_update(adv_elo['tourney'], (p1, tournament), (p2, tournament), res1)
        _elo_update(adv_elo['round_'], (p1, round_), (p2, round_), res1)
        _elo_update(adv_elo['tier'], (p1, p1_opp_tier), (p2, p2_opp_tier), res1)
        _elo_update(adv_elo['recent'], p1, p2, res1, K_mult=1.5)
        _elo_update(adv_elo['clutch'], p1, p2, res1, K_mult=clutch_w)

        # ── Form (add_form_features) ──────────────────────────────────────────
        fd = form_data
        if p1_won:
            fd['streak'][p1] = max(0, fd['streak'][p1]) + 1
            fd['streak'][p2] = min(0, fd['streak'][p2]) - 1
        else:
            fd['streak'][p1] = min(0, fd['streak'][p1]) - 1
            fd['streak'][p2] = max(0, fd['streak'][p2]) + 1

        for p, won in [(p1, p1_won), (p2, not p1_won)]:
            v = 1 if won else 0
            fd['last_10'][p].append(v)
            if len(fd['last_10'][p]) > 10:
                fd['last_10'][p].pop(0)
            fd['last_30_days'][p].append((v, date))
            fd['surf_form'][p][surface].append(v)
            if len(fd['surf_form'][p][surface]) > 20:
                fd['surf_form'][p][surface].pop(0)
            fd['tourn_form'][p][tournament].append(v)
            if len(fd['tourn_form'][p][tournament]) > 10:
                fd['tourn_form'][p][tournament].pop(0)
            if tournament in _GRAND_SLAMS:
                fd['gs_form'][p].append(v)
                if len(fd['gs_form'][p]) > 8:
                    fd['gs_form'][p].pop(0)

        # ── Set history (add_player_set_history via analyze_set_score) ────────
        si = analyze_set_score(str(score), winner, p1, p2)
        deciding = si['sets_played'] >= 3
        comeback = si['comeback_win']
        dominant = si['dominant_win']
        tb1 = si.get('p1_tiebreaks_won', 0)
        tb2 = si.get('p2_tiebreaks_won', 0)
        total_g = si.get('total_games', 0)

        if deciding:
            set_perf[p1]['deciding_sets'].append(1 if p1_won else 0)
            set_perf[p2]['deciding_sets'].append(1 if not p1_won else 0)

        if comeback:
            set_perf[winner]['comebacks'].append(1)
            other = p2 if winner == p1 else p1
            set_perf[other]['comebacks'].append(0)

        if dominant:
            set_perf[winner]['dominant_wins'].append(1)
            other = p2 if winner == p1 else p1
            set_perf[other]['dominant_wins'].append(0)

        if tb1 + tb2 > 0:
            for player, tb, other_tb in [(p1, tb1, tb2), (p2, tb2, tb1)]:
                set_perf[player]['tiebreaks_faced'].append(1)
                set_perf[player]['tiebreaks_won'].append(1 if tb > other_tb else 0)
                if len(set_perf[player]['tiebreaks_faced']) > 20:
                    set_perf[player]['tiebreaks_faced'].pop(0)
                    set_perf[player]['tiebreaks_won'].pop(0)

        for player in [p1, p2]:
            set_perf[player]['recent_games'].append(total_g)
            if len(set_perf[player]['recent_games']) > 5:
                set_perf[player]['recent_games'].pop(0)

        # ── Serve rolling stats (add_serve_rolling_features) ─────────────────
        def _sdiv(n, d):
            return float(n) / float(d) if (d and not np.isnan(float(d)) and float(d) > 0) else float('nan')

        for prefix, player in (('p1', p1), ('p2', p2)):
            try:
                ace   = float(row.get(f'{prefix}_ace',   0) or 0)
                svpt  = float(row.get(f'{prefix}_svpt',  0) or 0)
                in1st = float(row.get(f'{prefix}_1stIn', 0) or 0)
                won1  = float(row.get(f'{prefix}_1stWon',0) or 0)
                won2  = float(row.get(f'{prefix}_2ndWon',0) or 0)
                svgms = float(row.get(f'{prefix}_SvGms', 0) or 0)
                bpsvd = float(row.get(f'{prefix}_bpSaved',0) or 0)
                bpfcd = float(row.get(f'{prefix}_bpFaced',0) or 0)
            except (TypeError, ValueError):
                continue

            # Only update if this match actually has serve data
            if svpt > 0:
                vals = {
                    'spw':      _sdiv(won1 + won2, svpt),
                    'fsp':      _sdiv(in1st, svpt),
                    'ace_rate': _sdiv(ace, svpt),
                    'bp_save':  _sdiv(bpsvd, bpfcd),
                    'svc_hold': _sdiv(svgms - bpfcd + bpsvd, svgms),
                }
                sr = serve_roll[player]
                for m, v in vals.items():
                    if not np.isnan(v):
                        sr[m].append(v)
                        if len(sr[m]) > 10:
                            sr[m].pop(0)

        # ── H2H ───────────────────────────────────────────────────────────────
        h2h[(winner, p2 if winner == p1 else p1)] += 1
        surf_h2h[(winner, p2 if winner == p1 else p1, surface)] += 1

        # ── Rank history ──────────────────────────────────────────────────────
        if not pd.isna(r1):
            rank_history[p1].append((date, float(r1)))
        if not pd.isna(r2):
            rank_history[p2].append((date, float(r2)))

        last_date[p1] = date
        last_date[p2] = date
        last_surface[p1] = surface
        last_surface[p2] = surface

    # ── Build per-player snapshot ─────────────────────────────────────────────
    all_players = set(df['Player_1'].tolist()) | set(df['Player_2'].tolist())
    player_state = {}

    for player in all_players:
        # Rank trend: rank improvement over last 90 days
        rh = rank_history[player]
        rank_trend = 0.0
        if rh:
            curr_date, curr_rank = rh[-1]
            cutoff = curr_date - pd.Timedelta(days=90)
            old = [r for d, r in rh if d <= cutoff]
            if old:
                rank_trend = old[-1] - curr_rank  # positive = rank number fell = improved

        player_state[player] = {
            'elo':       elo[player],
            'surf_elo':  {s: surf_elo[(player, s)] for s in SURFACES},
            # Advanced Elo: keyed by tournament/round/tier only (player axis stripped)
            'tourney_elo': {t: adv_elo['tourney'][(player, t)]
                            for (p, t) in list(adv_elo['tourney'].keys()) if p == player},
            'round_elo':   {r: adv_elo['round_'][(player, r)]
                            for (p, r) in list(adv_elo['round_'].keys()) if p == player},
            'tier_elo':    {t: adv_elo['tier'][(player, t)]
                            for (p, t) in list(adv_elo['tier'].keys()) if p == player},
            'recent_elo':  adv_elo['recent'][player],
            'clutch_elo':  adv_elo['clutch'][player],
            # Form
            'streak':       form_data['streak'][player],
            'last_10':      list(form_data['last_10'][player]),
            'last_30_days': list(form_data['last_30_days'][player]),  # [(result, date)]
            'surf_form':    {s: list(v) for s, v in form_data['surf_form'][player].items()},
            'tourn_form':   {t: list(v) for t, v in form_data['tourn_form'][player].items()},
            'gs_form':      list(form_data['gs_form'][player]),
            # Set history
            'set_perf':     {k: list(v) for k, v in set_perf[player].items()},
            # Serve rolling averages (nan when no data available)
            'serve_roll': {
                m: (float(np.nanmean(serve_roll[player][m]))
                    if serve_roll[player][m] else float('nan'))
                for m in _SERVE_METRICS
            },
            # Metadata
            'rank_trend':   rank_trend,
            'last_date':    last_date.get(player),
            'last_surface': last_surface.get(player, ''),
        }

    # ── Fit label encoders (same data as feature_engineer uses) ───────────────
    encoders = {}
    if is_atp and 'Series' in df.columns:
        le_s = LabelEncoder().fit(df['Series'].astype(str))
        encoders['series_classes'] = le_s.classes_
    else:
        encoders['series_classes'] = np.array(['0'])

    le_t = LabelEncoder().fit(df['Tournament'].astype(str))
    encoders['tournament_classes'] = le_t.classes_

    le_r = LabelEncoder().fit(df['Round'].astype(str))
    encoders['round_classes'] = le_r.classes_

    return {
        'players':  player_state,
        'h2h':      dict(h2h),
        'surf_h2h': dict(surf_h2h),
        'encoders': encoders,
    }


class Command(BaseCommand):
    help = 'Precompute per-player state snapshots for O(1) inference'

    def add_arguments(self, parser):
        parser.add_argument('--tour', choices=['atp', 'wta', 'both'], default='both')

    def handle(self, *args, **options):
        tour_arg = options['tour']
        tours = ['atp', 'wta'] if tour_arg == 'both' else [tour_arg]

        _HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        data_dir = os.path.join(os.path.dirname(_HERE), 'data')

        for tour in tours:
            self.stdout.write(f"Building {tour.upper()} snapshot...")
            try:
                df = load_processed_csv(tour)
                snap = _build_snapshot(df, is_atp=(tour == 'atp'))
                n_p = len(snap['players'])
                n_h = len(snap['h2h'])
                out = os.path.join(data_dir, f'player_snapshot_{tour}.pkl')
                joblib.dump(snap, out)
                self.stdout.write(
                    self.style.SUCCESS(f"  {n_p} players, {n_h} H2H pairs → {out}")
                )
            except Exception as e:
                self.stdout.write(self.style.ERROR(f"  Failed for {tour}: {e}"))
                import traceback
                traceback.print_exc()
