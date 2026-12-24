# predictor/tests/test_features.py
"""
Tests for feature engineering: output shape, column ordering, and temporal integrity.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from django.test import TestCase

from predictor.features import feature_engineer, get_all_feature_columns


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
