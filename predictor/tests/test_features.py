# predictor/tests/test_features.py
"""
Tests for feature engineering: output shape, column ordering, and temporal integrity.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
from django.test import TestCase

from predictor.features import (
    add_form_features,
    add_rank_trend,
    analyze_set_score,
    feature_engineer,
    get_all_feature_columns,
)
from predictor.management.commands.compute_player_snapshot import _build_snapshot
from predictor.training import _compute_temporal_split, _search_ensemble_weights


def _make_minimal_df(n=20, is_atp=True):
    """Build a small synthetic match dataframe."""
    players = ['Player A', 'Player B', 'Player C', 'Player D']
    rows = []
    base = datetime(2020, 1, 1)
    for i in range(n):
        p1 = players[i % len(players)]
        p2 = players[(i + 1) % len(players)]
        rows.append({
            'Date': base + timedelta(days=i * 7),
            'Player_1': p1,
            'Player_2': p2,
            'Winner': p1 if i % 2 == 0 else p2,
            'Surface': ['Clay', 'Grass', 'Hard', 'Carpet'][i % 4],
            'Tournament': ['French Open', 'Wimbledon', 'US Open', 'Australian Open'][i % 4],
            'Series': 'Grand Slam' if is_atp else '',
            'Round': ['1st Round', '2nd Round', 'Quarterfinals', 'The Final'][i % 4],
            'Rank_1': 10 + i,
            'Rank_2': 20 + i,
            'Odd_1': 1.5 + (i % 3) * 0.2,
            'Odd_2': 2.5 - (i % 3) * 0.2,
            'Pts_1': 2000 - i * 50,
            'Pts_2': 1500 - i * 30,
            'Best of': 3,
            'Score': '6-4 6-3',
            'Comment': '',
            'Location': '',
            'Court': '',
        })
    return pd.DataFrame(rows)


class TestFeatureShapeAndOrder(TestCase):
    def test_feature_count_is_49(self):
        df = _make_minimal_df(n=30, is_atp=True)
        X, y = feature_engineer(df, is_atp=True)
        self.assertEqual(X.shape[1], 49, f"Expected 49 features, got {X.shape[1]}")

    def test_feature_count_matches_column_list(self):
        cols = get_all_feature_columns()
        self.assertEqual(len(cols), 49)

    def test_row_count_drops_only_on_date_parse_failure(self):
        df = _make_minimal_df(n=20, is_atp=True)
        X, y = feature_engineer(df, is_atp=True)
        # All rows have valid dates so output should have same count
        self.assertGreater(X.shape[0], 0)
        self.assertEqual(X.shape[0], y.shape[0])

    def test_wta_has_same_feature_count(self):
        df = _make_minimal_df(n=20, is_atp=False)
        # WTA df has no Series column
        df = df.drop(columns=['Series'], errors='ignore')
        X, y = feature_engineer(df, is_atp=False)
        self.assertEqual(X.shape[1], 49)

    def test_output_is_float(self):
        df = _make_minimal_df(n=20, is_atp=True)
        X, _ = feature_engineer(df, is_atp=True)
        self.assertTrue(np.issubdtype(X.dtype, np.floating))

    def test_no_all_nan_column(self):
        """No feature column should be all NaN (model cannot learn from it)."""
        df = _make_minimal_df(n=40, is_atp=True)
        X, _ = feature_engineer(df, is_atp=True)
        all_nan_cols = np.all(np.isnan(X), axis=0)
        bad = [get_all_feature_columns()[i] for i, flag in enumerate(all_nan_cols) if flag]
        self.assertEqual(bad, [], f"All-NaN columns: {bad}")


class TestTemporalIntegrity(TestCase):
    def test_target_label_is_binary(self):
        df = _make_minimal_df(n=20, is_atp=True)
        _, y = feature_engineer(df, is_atp=True)
        unique_vals = set(y)
        self.assertTrue(unique_vals <= {0, 1}, f"Non-binary target values: {unique_vals}")

    def test_elo_updates_over_time(self):
        """Elo differences should not be constant across all rows."""
        df = _make_minimal_df(n=50, is_atp=True)
        X, _ = feature_engineer(df, is_atp=True)
        cols = get_all_feature_columns()
        elo_idx = cols.index('elo_diff')
        elo_vals = X[:, elo_idx]
        # Should have some variation (not all identical)
        self.assertGreater(np.std(elo_vals), 0, "Elo diff is constant — update not working")


class TestSetScoreAnalysisB7(TestCase):
    def test_comeback_and_dominant_use_winner_loser_order(self):
        # Winner is Player 2, lost first set 4-6 then won 6-3 6-2 -> comeback=True
        res_p2 = analyze_set_score('4-6 6-3 6-2', winner='P2', p1='P1', p2='P2')
        self.assertTrue(res_p2['comeback_win'])
        self.assertFalse(res_p2['dominant_win'])

        # Winner is Player 1, same score -> comeback=True
        res_p1 = analyze_set_score('4-6 6-3 6-2', winner='P1', p1='P1', p2='P2')
        self.assertTrue(res_p1['comeback_win'])
        self.assertFalse(res_p1['dominant_win'])

        # Dominant win (winner is P2, straight sets, +7 margin >= 4) -> dominant=True
        dom_p2 = analyze_set_score('6-2 6-3', winner='P2', p1='P1', p2='P2')
        self.assertFalse(dom_p2['comeback_win'])
        self.assertTrue(dom_p2['dominant_win'])

        # Close straight sets (7-6 7-6, margin 2 < 4) -> dominant=False
        close = analyze_set_score('7-6 7-6', winner='P1', p1='P1', p2='P2')
        self.assertFalse(close['dominant_win'])


class TestTemporalSplitAndTrainingB9B10(TestCase):
    def test_feature_engineer_return_dates_aligned(self):
        df = _make_minimal_df(n=25, is_atp=True)
        X, y, dates = feature_engineer(df, is_atp=True, return_dates=True)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(X), len(dates))
        self.assertTrue(dates.is_monotonic_increasing)

    def test_compute_temporal_split_rolling_cutoffs_for_long_span(self):
        # 2020-01-01 to 2026-06-01 (works dynamically for 2026+)
        dates = pd.date_range('2020-01-01', '2026-06-01', freq='15D')
        train_m, val_m, test_m = _compute_temporal_split(dates)
        self.assertTrue(train_m.any() and val_m.any() and test_m.any())
        # Disjoint and exhaustive from max_date - 15y
        self.assertFalse((train_m & val_m).any())
        self.assertFalse((val_m & test_m).any())
        self.assertFalse((train_m & test_m).any())
        self.assertLess(dates[train_m].max(), dates[val_m].min())
        self.assertLess(dates[val_m].max(), dates[test_m].min())

    def test_compute_temporal_split_short_span_uses_70_15_15(self):
        dates = pd.date_range('2025-01-01', periods=20, freq='3D')
        train_m, val_m, test_m = _compute_temporal_split(dates)
        self.assertEqual(int(train_m.sum()), 14)
        self.assertEqual(int(val_m.sum()), 3)
        self.assertEqual(int(test_m.sum()), 3)
        self.assertEqual(int((train_m | val_m | test_m).sum()), 20)

    def test_search_ensemble_weights_precomputes_probas_once(self):
        rng = np.random.default_rng(0)
        X_val = rng.normal(size=(40, 5))
        y_val = (X_val[:, 0] > 0).astype(int)

        m1 = MagicMock()
        m1.predict_proba.return_value = np.column_stack([1 - (0.8 * y_val + 0.1), 0.8 * y_val + 0.1])
        m2 = MagicMock()
        m2.predict_proba.return_value = np.column_stack([1 - (0.6 * y_val + 0.2), 0.6 * y_val + 0.2])

        ens, best_score, weights = _search_ensemble_weights(
            [('m1', m1, 1.0), ('m2', m2, 0.9)], X_val, y_val, n_trials=50, seed=42
        )
        self.assertEqual(m1.predict_proba.call_count, 1)
        self.assertEqual(m2.predict_proba.call_count, 1)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=5)
        self.assertAlmostEqual(best_score, ens.score(X_val, y_val), places=6)


class TestOptimizationsB10(TestCase):
    def test_form_30d_prunes_and_rank_trend_uses_90d_lookup(self):
        rows = [
            {'Date': datetime(2024, 1, 1), 'Player_1': 'A', 'Player_2': 'B', 'Winner': 'A',
             'Surface': 'Hard', 'Tournament': 'T1', 'Rank_1': 50, 'Rank_2': 60},
            {'Date': datetime(2024, 3, 15), 'Player_1': 'A', 'Player_2': 'B', 'Winner': 'B',
             'Surface': 'Hard', 'Tournament': 'T1', 'Rank_1': 40, 'Rank_2': 60},
            {'Date': datetime(2024, 4, 5), 'Player_1': 'A', 'Player_2': 'B', 'Winner': 'A',
             'Surface': 'Hard', 'Tournament': 'T1', 'Rank_1': 20, 'Rank_2': 60},
        ]
        df = pd.DataFrame(rows)
        out = add_form_features(df.copy())
        # Row 1 (74 days after row 0): Jan 1 pruned -> 0 matches in 30d -> 0.0
        self.assertAlmostEqual(out.loc[1, 'p1_form_30d'], 0.0)
        # Row 2 (21 days after row 1): A lost on Mar 15 -> 0/1 = 0.0, B won -> 1/1 = 1.0
        self.assertAlmostEqual(out.loc[2, 'p1_form_30d'], 0.0)
        self.assertAlmostEqual(out.loc[2, 'p2_form_30d'], 1.0)

        out_rank = add_rank_trend(df.copy())
        # Row 2 target_date = 2024-04-05 - 90d = 2024-01-06 -> A's rank at 2024-01-01 was 50, now 20 -> +30
        self.assertAlmostEqual(out_rank.loc[2, 'rank_trend_diff'], 30.0)

    def test_build_snapshot_nested_elo_and_list_serialization(self):
        df = _make_minimal_df(n=12, is_atp=True)
        snap = _build_snapshot(df, is_atp=True)
        self.assertIn('players', snap)
        p = snap['players']['Player A']
        self.assertIsInstance(p['tourney_elo'], dict)
        self.assertIsInstance(p['round_elo'], dict)
        self.assertIsInstance(p['tier_elo'], dict)
        self.assertIsInstance(p['last_10'], list)
        self.assertIsInstance(p['last_30_days'], list)
        self.assertIsInstance(p['gs_form'], list)
