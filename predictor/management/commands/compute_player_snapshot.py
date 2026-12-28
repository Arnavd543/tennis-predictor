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

import joblib
import numpy as np
import pandas as pd
from django.core.management.base import BaseCommand
from sklearn.preprocessing import LabelEncoder

from predictor.features import PlayerStateTracker
from predictor.ml_utils import load_processed_csv


def _build_snapshot(df: pd.DataFrame, is_atp: bool) -> dict:
    """
    Walk match history chronologically via PlayerStateTracker and capture each
    player's running state so snapshot inference matches feature_engineer().
    """
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)

    tracker = PlayerStateTracker()
    tracker.process_dataframe(df)

    encoders = {}
    if is_atp and 'Series' in df.columns:
        encoders['series_classes'] = LabelEncoder().fit(df['Series'].astype(str)).classes_
    else:
        encoders['series_classes'] = np.array(['0'])
    encoders['tournament_classes'] = LabelEncoder().fit(df['Tournament'].astype(str)).classes_
    encoders['round_classes'] = LabelEncoder().fit(df['Round'].astype(str)).classes_

    all_players = set(df['Player_1'].tolist()) | set(df['Player_2'].tolist())
    return tracker.to_snapshot(encoders, players=all_players)


class Command(BaseCommand):
    help = 'Precompute per-player state snapshots for O(1) inference'

    def add_arguments(self, parser):
        parser.add_argument('--tour', choices=['atp', 'wta', 'both'], default='both')

    def handle(self, *args, **options):
        tour_arg = options['tour']
        tours = ['atp', 'wta'] if tour_arg == 'both' else [tour_arg]

        here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        data_dir = os.path.join(os.path.dirname(here), 'data')

        for tour in tours:
            self.stdout.write(f"Building {tour.upper()} snapshot...")
            try:
                df = load_processed_csv(tour)
                snap = _build_snapshot(df, is_atp=(tour == 'atp'))
                out = os.path.join(data_dir, f'player_snapshot_{tour}.pkl')
                joblib.dump(snap, out)
                self.stdout.write(
                    self.style.SUCCESS(f"  {len(snap['players'])} players, {len(snap['h2h'])} H2H pairs → {out}")
                )
            except Exception as e:
                self.stdout.write(self.style.ERROR(f"  Failed for {tour}: {e}"))
                import traceback
                traceback.print_exc()
