# predictor/tests/test_encodings.py
"""
Tests for categorical encoding consistency — surface map, round map, and snapshot encoders.
"""

from django.test import TestCase


class TestSurfaceMap(TestCase):
    """Verify SURFACE_MAP covers all surfaces seen in training."""

    TRAINING_SURFACES = ['Clay', 'Grass', 'Hard', 'Carpet']

    def test_all_surfaces_covered(self):
        from predictor.predictor_utils import _SURFACE_MAP
        for surf in self.TRAINING_SURFACES:
            self.assertIn(surf, _SURFACE_MAP,
                          f"Surface '{surf}' not in _SURFACE_MAP")

    def test_surface_values_unique(self):
        from predictor.predictor_utils import _SURFACE_MAP
        vals = list(_SURFACE_MAP.values())
        self.assertEqual(len(vals), len(set(vals)), "Duplicate encoding values in _SURFACE_MAP")


class TestRoundImportanceMap(TestCase):
    """Verify ROUND_IMP covers all round names seen in Kaggle data."""

    KAGGLE_ROUNDS = [
        '1st Round', '2nd Round', '3rd Round', '4th Round',
        'Quarterfinals', 'Semifinals', 'The Final', 'Round Robin',
    ]

    def test_all_rounds_covered(self):
        from predictor.predictor_utils import _ROUND_IMP
        for r in self.KAGGLE_ROUNDS:
            self.assertIn(r, _ROUND_IMP,
                          f"Round '{r}' not in _ROUND_IMP")


class TestGrandSlamSet(TestCase):
    def test_four_grand_slams(self):
        from predictor.predictor_utils import _GRAND_SLAM_SET
        self.assertEqual(len(_GRAND_SLAM_SET), 4)

    def test_grand_slam_names_match_feature_eng(self):
        from predictor.predictor_utils import _GRAND_SLAM_SET
        from predictor.features import _GRAND_SLAMS
        self.assertEqual(_GRAND_SLAM_SET, _GRAND_SLAMS)


class TestSnapshotEncoders(TestCase):
    """Verify snapshot LabelEncoder classes are consistent with feature_engineer."""

    def setUp(self):
        from predictor.predictor_utils import _get_snapshot
        self.snap = _get_snapshot('atp')

    def test_snapshot_has_encoders(self):
        if self.snap is None:
            self.skipTest("Snapshot not available — run compute_player_snapshot first")
        self.assertIn('encoders', self.snap)
        enc = self.snap['encoders']
        for key in ('series_classes', 'tournament_classes', 'round_classes'):
            self.assertIn(key, enc, f"Missing encoder: {key}")

    def test_kaggle_rounds_in_snapshot_encoder(self):
        if self.snap is None:
            self.skipTest("Snapshot not available")
        classes = self.snap['encoders']['round_classes']
        expected = ['1st Round', '2nd Round', '3rd Round', 'The Final', 'Semifinals']
        for r in expected:
            self.assertIn(r, classes, f"Round '{r}' not in snapshot encoder")

    def test_grand_slams_in_tournament_encoder(self):
        if self.snap is None:
            self.skipTest("Snapshot not available")
        classes = self.snap['encoders']['tournament_classes']
        for gs in ['French Open', 'Wimbledon', 'US Open', 'Australian Open']:
            self.assertIn(gs, classes, f"Grand Slam '{gs}' not in tournament encoder")
