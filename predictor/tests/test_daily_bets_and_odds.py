# predictor/tests/test_daily_bets_and_odds.py
"""
Offline tests for fetch_daily_bets winner polarity (B1) and odds_client (B5).
"""

import io
import json
import os
from datetime import datetime, timezone
from unittest.mock import patch

from django.core.management import call_command
from django.test import TestCase

from predictor.odds_client import _best_odds_for_players, _fetch_sport_matches


class TestBestOddsForPlayers(TestCase):
    def test_empty_bookmakers_returns_none_pair(self):
        self.assertEqual(_best_odds_for_players([], 'Player One', 'Player Two'), (None, None))

    def test_skips_invalid_and_low_odds_and_takes_max(self):
        bookmakers = [
            {
                'markets': [{
                    'key': 'h2h',
                    'outcomes': [
                        {'name': 'Player One', 'price': 1.00},
                        {'name': 'Player Two', 'price': 'not-a-number'},
                    ],
                }]
            },
            {
                'markets': [{
                    'key': 'h2h',
                    'outcomes': [
                        {'name': 'Player One', 'price': 1.85},
                        {'name': 'Player Two', 'price': 2.05},
                    ],
                }]
            },
            {
                'markets': [{
                    'key': 'h2h',
                    'outcomes': [
                        {'name': 'Player One', 'price': 1.95},
                    ],
                }]
            },
        ]
        self.assertEqual(_best_odds_for_players(bookmakers, 'Player One', 'Player Two'), (1.95, 2.05))

    def test_missing_one_player_returns_none_for_that_player(self):
        bookmakers = [{
            'markets': [{
                'key': 'h2h',
                'outcomes': [{'name': 'Player One', 'price': 1.75}],
            }]
        }]
        self.assertEqual(_best_odds_for_players(bookmakers, 'Player One', 'Player Two'), (1.75, None))


class _FakeHTTPResponse:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode('utf-8')

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestFetchSportMatches(TestCase):
    def test_skips_events_missing_odds_and_sets_tour_aware_best_of(self):
        events = [
            {
                'home_team': 'Carlos Alcaraz',
                'away_team': 'Jannik Sinner',
                'sport_title': 'Wimbledon',
                'commence_time': '2025-07-10T13:00:00Z',
                'bookmakers': [{
                    'markets': [{
                        'key': 'h2h',
                        'outcomes': [
                            {'name': 'Carlos Alcaraz', 'price': 1.80},
                            {'name': 'Jannik Sinner', 'price': 2.10},
                        ],
                    }]
                }],
            },
            {
                'home_team': 'Missing Odds A',
                'away_team': 'Missing Odds B',
                'sport_title': 'Wimbledon',
                'commence_time': '2025-07-10T15:00:00Z',
                'bookmakers': [{
                    'markets': [{
                        'key': 'h2h',
                        'outcomes': [{'name': 'Missing Odds A', 'price': 1.50}],
                    }]
                }],
            },
        ]

        with patch('predictor.odds_client.urllib.request.urlopen', return_value=_FakeHTTPResponse(events)):
            atp_matches = _fetch_sport_matches('tennis_atp_wimbledon', 'key', 'atp')
        with patch('predictor.odds_client.urllib.request.urlopen', return_value=_FakeHTTPResponse(events)):
            wta_matches = _fetch_sport_matches('tennis_wta_wimbledon', 'key', 'wta')

        self.assertEqual(len(atp_matches), 1)
        self.assertEqual(atp_matches[0]['best_of'], 5)
        self.assertEqual(len(wta_matches), 1)
        self.assertEqual(wta_matches[0]['best_of'], 3)


class TestFetchDailyBetsPolarity(TestCase):
    @patch('predictor.management.commands.fetch_daily_bets.post_to_slack', return_value=True)
    @patch('predictor.management.commands.fetch_daily_bets.predict_wta_winner_with_confidence')
    @patch('predictor.management.commands.fetch_daily_bets.predict_atp_winner_with_confidence')
    @patch('predictor.management.commands.fetch_daily_bets.fetch_today_matches')
    def test_p1_wins_flag_selects_correct_player_and_odd(
        self, mock_fetch, mock_atp, mock_wta, mock_slack
    ):
        now = datetime(2025, 6, 1, 12, 0, tzinfo=timezone.utc)
        mock_fetch.side_effect = [
            [{
                'player_1': 'Alcaraz C.',
                'player_2': 'Zverev A.',
                'odd_1': 2.00,
                'odd_2': 1.90,
                'tournament': 'French Open',
                'surface': 'Clay',
                'series': 'Grand Slam',
                'best_of': 5,
                'commence_time': now,
                'tour': 'atp',
            }],
            [{
                'player_1': 'Swiatek I.',
                'player_2': 'Gauff C.',
                'odd_1': 1.30,
                'odd_2': 4.00,
                'tournament': 'French Open',
                'surface': 'Clay',
                'series': 'Grand Slam',
                'best_of': 3,
                'commence_time': now,
                'tour': 'wta',
            }],
        ]
        # ATP: p1_wins=1 -> Alcaraz C. @ 2.00 (implied 0.50, conf 70% -> edge +0.20)
        mock_atp.return_value = (1, 70.0, 'Enhanced')
        # WTA: p1_wins=0 -> Gauff C. @ 4.00 (implied 0.25, conf 65% -> edge +0.40)
        mock_wta.return_value = (0, 65.0, 'Enhanced')

        out = io.StringIO()
        with patch.dict(os.environ, {'ODDS_API_KEY': 'test-key', 'SLACK_WEBHOOK_URL': 'https://hooks.slack.test/x'}):
            call_command('fetch_daily_bets', stdout=out)

        mock_slack.assert_called_once()
        bets = mock_slack.call_args[0][1]
        self.assertEqual(len(bets), 2)

        # Sorted by edge descending: WTA Gauff (+0.40) then ATP Alcaraz (+0.20)
        self.assertEqual(bets[0]['predicted_player'], 'Gauff C.')
        self.assertAlmostEqual(bets[0]['predicted_odd'], 4.00)
        self.assertAlmostEqual(bets[0]['market_prob'], 0.25)
        self.assertAlmostEqual(bets[0]['edge'], 0.40)

        self.assertEqual(bets[1]['predicted_player'], 'Alcaraz C.')
        self.assertAlmostEqual(bets[1]['predicted_odd'], 2.00)
        self.assertAlmostEqual(bets[1]['market_prob'], 0.50)
        self.assertAlmostEqual(bets[1]['edge'], 0.20)
