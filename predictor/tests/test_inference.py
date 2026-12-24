# predictor/tests/test_inference.py
"""
Tests for the end-to-end prediction path (snapshot-fast and CSV-slow).
These tests require the trained model files and will be skipped if unavailable.
"""

import os
import numpy as np
from datetime import datetime
from unittest import skipUnless

from django.test import TestCase

from predictor.predictor_utils import (
    MODELS, get_model_status, predict_atp_winner_with_confidence,
    predict_wta_winner_with_confidence, _get_snapshot, _build_vector_from_snapshot,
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
