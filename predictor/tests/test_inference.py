# predictor/tests/test_inference.py
"""
Tests for the end-to-end prediction path (snapshot-fast and CSV-slow).
These tests require the trained model files and will be skipped if unavailable.
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime
from unittest import skipUnless
from unittest.mock import patch

from django.test import TestCase

from predictor.predictor_utils import (
    MODELS, get_model_status, predict_atp_winner_with_confidence,
    predict_wta_winner_with_confidence, _get_snapshot, _build_vector_from_snapshot,
    _prepare_enhanced_features,
)
from predictor.features import get_all_feature_columns


ATP_AVAILABLE  = MODELS.get('enhanced_atp') is not None
WTA_AVAILABLE  = MODELS.get('enhanced_wta') is not None
SNAP_AVAILABLE = _get_snapshot('atp') is not None


class TestModelStatus(TestCase):
    def test_model_status_returns_dict(self):
        status = get_model_status()
        self.assertIsInstance(status, dict)
        self.assertIn('enhanced_atp', status)
        self.assertIn('enhanced_wta', status)
        for v in status.values():
            self.assertIsInstance(v, bool)


@skipUnless(ATP_AVAILABLE, "ATP model not available — run train_models first")
class TestAtpPrediction(TestCase):
    def _predict(self, p1='Djokovic N.', p2='Nadal R.', surface='Clay',
                 tournament='French Open', round_='The Final', series='Grand Slam',
                 o1=1.5, o2=2.5, r1=1, r2=2):
        return predict_atp_winner_with_confidence(
            p1, p2, surface, datetime(2024, 6, 1), tournament,
            round_, r1, r2, o1, o2, 2000, 1900, 5, series=series,
        )

    def test_returns_valid_winner(self):
        flag, conf, model_type = self._predict()
        self.assertIn(flag, (0, 1))

    def test_confidence_in_valid_range(self):
        _, conf, _ = self._predict()
        self.assertGreaterEqual(conf, 50.0)
        self.assertLessEqual(conf, 100.0)

    def test_model_type_is_enhanced(self):
        _, _, model_type = self._predict()
        self.assertEqual(model_type, 'Enhanced')

    def test_prediction_is_deterministic(self):
        r1 = self._predict()
        r2 = self._predict()
        self.assertEqual(r1[0], r2[0])
        self.assertAlmostEqual(r1[1], r2[1], places=3)

    def test_odds_flip_changes_confidence(self):
        """Swapping odds should change the predicted winner."""
        flag1, conf1, _ = self._predict(o1=1.2, o2=5.0)
        flag2, conf2, _ = self._predict(o1=5.0, o2=1.2)
        # At least one of flag or confidence should differ
        self.assertFalse(flag1 == flag2 and abs(conf1 - conf2) < 0.1,
                         "Swapping odds had no effect on prediction")


@skipUnless(WTA_AVAILABLE, "WTA model not available — run train_models first")
class TestWtaPrediction(TestCase):
    def test_basic_prediction(self):
        flag, conf, model_type = predict_wta_winner_with_confidence(
            'Swiatek I.', 'Sabalenka A.', 'Clay', datetime(2024, 5, 1),
            'French Open', 'The Final', 1, 2, 1.3, 3.0, 8000, 5000, 3,
        )
        self.assertIn(flag, (0, 1))
        self.assertGreaterEqual(conf, 50.0)
        self.assertEqual(model_type, 'Enhanced')


@skipUnless(SNAP_AVAILABLE, "Snapshot not available — run compute_player_snapshot first")
class TestSnapshotInference(TestCase):
    def test_snapshot_has_players(self):
        snap = _get_snapshot('atp')
        self.assertIn('players', snap)
        self.assertGreater(len(snap['players']), 100)

    def test_snapshot_has_h2h(self):
        snap = _get_snapshot('atp')
        self.assertIn('h2h', snap)

    def test_snapshot_vector_shape(self):
        snap = _get_snapshot('atp')
        players = list(snap['players'].keys())
        if len(players) < 2:
            self.skipTest("Not enough players in snapshot")
        p1, p2 = players[0], players[1]
        vec = _build_vector_from_snapshot(
            snap, p1, p2, 'Hard', datetime(2024, 1, 15),
            'Australian Open', 'The Final', 5, 10, 1.5, 2.5, 1000, 800, 3,
            series='Grand Slam',
        )
        self.assertIsNotNone(vec)
        expected = len(get_all_feature_columns())  # 49 after serve features enabled
        self.assertEqual(vec.shape, (1, expected),
                         f"Expected (1, {expected}), got {vec.shape}")

    def test_snapshot_vector_no_nan(self):
        snap = _get_snapshot('atp')
        players = list(snap['players'].keys())
        if len(players) < 2:
            self.skipTest("Not enough players in snapshot")
        p1, p2 = players[0], players[1]
        vec = _build_vector_from_snapshot(
            snap, p1, p2, 'Clay', datetime(2024, 5, 1),
            'French Open', 'Semifinals', 3, 7, 1.8, 2.0, 1200, 900, 3,
        )
        self.assertIsNotNone(vec)
        nan_count = int(np.isnan(vec).sum())
        self.assertEqual(nan_count, 0, f"Snapshot vector has {nan_count} NaN values")

    @skipUnless(ATP_AVAILABLE, "ATP model not available")
    def test_snapshot_prediction_matches_model(self):
        """Snapshot-based prediction should return a valid result."""
        snap = _get_snapshot('atp')
        players = list(snap['players'].keys())
        if len(players) < 2:
            self.skipTest("Not enough players in snapshot")
        p1, p2 = players[0], players[1]
        flag, conf, model_type = predict_atp_winner_with_confidence(
            p1, p2, 'Hard', datetime(2024, 1, 15),
            'Australian Open', 'The Final', 5, 10, 1.5, 2.5, 1000, 800, 3,
            series='Grand Slam',
        )
        self.assertIn(flag, (0, 1))
        self.assertEqual(model_type, 'Enhanced')

    def test_unknown_players_stay_on_snapshot_fast_path(self):
        """Unknown players should use _DEFAULT_PLAYER_STATE without CSV fallback."""
        with patch('predictor.predictor_utils.load_processed_csv') as mock_csv:
            vec = _prepare_enhanced_features(
                'Brand New Player 1', 'Brand New Player 2',
                'Hard', datetime(2025, 1, 15),
                'Australian Open', '1st Round',
                150, 200, 1.8, 2.1, 300, 200, 3,
                series='Grand Slam', is_atp=True,
            )
        mock_csv.assert_not_called()
        self.assertEqual(vec.shape, (1, 49))
        self.assertEqual(int(np.isnan(vec).sum()), 0)


class TestSlowCsvFallbackB8(TestCase):
    def test_csv_fallback_filters_future_and_freezes_encoders(self):
        hist_df = pd.DataFrame([
            {
                'Date': '2024-01-10', 'Player_1': 'Alpha A.', 'Player_2': 'Beta B.',
                'Winner': 'Alpha A.', 'Surface': 'Hard', 'Tournament': 'Australian Open',
                'Series': 'Grand Slam', 'Round': '1st Round',
                'Rank_1': 10, 'Rank_2': 20, 'Odd_1': 1.5, 'Odd_2': 2.5,
                'Pts_1': 2000, 'Pts_2': 1500, 'Best of': 5, 'Score': '6-4 6-3 6-2',
            },
            {
                'Date': '2026-01-10', 'Player_1': 'Alpha A.', 'Player_2': 'Beta B.',
                'Winner': 'Beta B.', 'Surface': 'Hard', 'Tournament': 'Wimbledon',
                'Series': 'Grand Slam', 'Round': 'The Final',
                'Rank_1': 10, 'Rank_2': 20, 'Odd_1': 1.5, 'Odd_2': 2.5,
                'Pts_1': 2000, 'Pts_2': 1500, 'Best of': 5, 'Score': '6-4 6-3 6-2',
            },
        ])
        with patch('predictor.predictor_utils._get_snapshot', return_value=None), \
             patch('predictor.predictor_utils.load_processed_csv', return_value=hist_df):
            vec = _prepare_enhanced_features(
                'Alpha A.', 'Beta B.', 'Hard', datetime(2025, 1, 15),
                'Wimbledon', 'The Final', 10, 20, 1.5, 2.5, 2000, 1500, 5,
                series='Grand Slam', is_atp=True,
            )

        self.assertEqual(vec.shape, (1, 49))
        self.assertEqual(vec.dtype, np.float32)
        self.assertEqual(int(np.isnan(vec).sum()), 0)
        cols = get_all_feature_columns()
        # Future 2026 match (Beta B. win) must NOT leak into H2H as of 2025-01-15:
        # only the 2024 Alpha A. win counts -> h2h_diff == 1.0
        self.assertAlmostEqual(float(vec[0, cols.index('h2h_diff')]), 1.0)
        # Frozen encoder fitted on full hist_df knows 'Wimbledon' (index 1, vs 'Australian Open' 0)
        self.assertEqual(int(vec[0, cols.index('tournament_enc')]), 1)
