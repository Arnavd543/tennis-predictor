# predictor/management/commands/fetch_daily_bets.py
"""
Fetch today's ATP/WTA matches, run predictions, filter by edge, post to Slack.

Usage:
    python manage.py fetch_daily_bets
    python manage.py fetch_daily_bets --dry-run
    python manage.py fetch_daily_bets --min-confidence 65 --min-edge 8 --max-bets 3

Cron (7am daily):
    0 7 * * * cd /Users/arnav/projects/tennis-predictor && .venv/bin/python manage.py fetch_daily_bets >> logs/daily_bets.log 2>&1

Required env vars:
    ODDS_API_KEY       — from the-odds-api.com (free tier: 500 req/month)
    SLACK_WEBHOOK_URL  — Slack incoming webhook URL
"""

import os
import logging
from datetime import datetime, timezone

from django.core.management.base import BaseCommand

from predictor.odds_client import fetch_today_matches
from predictor.notifier import post_to_slack
from predictor.predictor_utils import (
    predict_atp_winner_with_confidence,
    predict_wta_winner_with_confidence,
)

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Fetch today\'s matches, predict winners, post top picks to Slack'

    def add_arguments(self, parser):
        parser.add_argument(
            '--min-confidence', type=float, default=62.0,
            help='Minimum model confidence %% to include a pick (default: 62)',
        )
        parser.add_argument(
            '--min-edge', type=float, default=5.0,
            help='Minimum edge %% (model confidence - market implied prob) (default: 5)',
        )
        parser.add_argument(
            '--max-bets', type=int, default=5,
            help='Maximum number of picks to post (default: 5)',
        )
        parser.add_argument(
            '--dry-run', action='store_true', default=False,
            help='Print picks to stdout instead of posting to Slack',
        )

    def handle(self, *args, **options):
        api_key      = os.getenv('ODDS_API_KEY', '')
        webhook_url  = os.getenv('SLACK_WEBHOOK_URL', '')
        min_conf     = options['min_confidence']
        min_edge     = options['min_edge'] / 100.0
        max_bets     = options['max_bets']
        dry_run      = options['dry_run']

        if not api_key:
            self.stdout.write(self.style.ERROR(
                'ODDS_API_KEY not set. Add it to .env and re-run.'
            ))
            return

        if not dry_run and not webhook_url:
            self.stdout.write(self.style.ERROR(
                'SLACK_WEBHOOK_URL not set. Add it to .env or use --dry-run.'
            ))
            return

        today = datetime.now(tz=timezone.utc)
        all_bets = []

        for tour in ('atp', 'wta'):
            self.stdout.write(f'Fetching {tour.upper()} matches...')
            matches = fetch_today_matches(tour, api_key)
            self.stdout.write(f'  {len(matches)} matches found.')

            for match in matches:
                p1 = match['player_1']
                p2 = match['player_2']

                try:
                    if tour == 'atp':
                        winner_idx, confidence, _ = predict_atp_winner_with_confidence(
                            p1, p2,
                            surface       = match['surface'],
                            tourney_date  = match['commence_time'],
                            tournament    = match['tournament'],
                            round_name    = '3rd Round',
                            player_1_rank = 50,
                            player_2_rank = 50,
                            odd1          = match['odd_1'],
                            odd2          = match['odd_2'],
                            pts1          = 0,
                            pts2          = 0,
                            best_of       = match['best_of'],
                            series        = match['series'],
                        )
                    else:
                        winner_idx, confidence, _ = predict_wta_winner_with_confidence(
                            p1, p2,
                            surface       = match['surface'],
                            tourney_date  = match['commence_time'],
                            tournament    = match['tournament'],
                            round_name    = '3rd Round',
                            player_1_rank = 50,
                            player_2_rank = 50,
                            odd1          = match['odd_1'],
                            odd2          = match['odd_2'],
                            pts1          = 0,
                            pts2          = 0,
                            best_of       = match['best_of'],
                        )
                except Exception as e:
                    logger.warning("Prediction failed for %s vs %s: %s", p1, p2, e)
                    continue

                predicted_player = p1 if winner_idx == 0 else p2
                predicted_odd    = match['odd_1'] if winner_idx == 0 else match['odd_2']
                market_prob      = 1.0 / max(predicted_odd, 1.01)
                edge             = (confidence / 100.0) - market_prob

                self.stdout.write(
                    f'  {p1} vs {p2} → {predicted_player} '
                    f'({confidence:.1f}% conf, {edge*100:+.1f}% edge)'
                )

                if confidence >= min_conf and edge >= min_edge:
                    all_bets.append({
                        'tour':             tour,
                        'player_1':         p1,
                        'player_2':         p2,
                        'tournament':       match['tournament'],
                        'surface':          match['surface'],
                        'commence_time':    match['commence_time'],
                        'predicted_player': predicted_player,
                        'confidence':       confidence,
                        'market_prob':      market_prob,
                        'edge':             edge,
                        'predicted_odd':    predicted_odd,
                    })

        # Sort by edge descending, cap at max_bets
        all_bets.sort(key=lambda x: x['edge'], reverse=True)
        top_bets = all_bets[:max_bets]

        self.stdout.write(
            f'\n{len(top_bets)} qualifying picks '
            f'(min confidence {min_conf:.0f}%, min edge {min_edge*100:.0f}%)'
        )
        for i, bet in enumerate(top_bets, 1):
            self.stdout.write(
                f'  {i}. {bet["predicted_player"]}  '
                f'conf={bet["confidence"]:.1f}%  edge={bet["edge"]*100:+.1f}%  '
                f'odds={bet["predicted_odd"]:.2f}'
            )

        if dry_run:
            self.stdout.write('\n--dry-run: skipping Slack post.')
            return

        ok = post_to_slack(webhook_url, top_bets, date=today)
        if ok:
            self.stdout.write(self.style.SUCCESS('Slack notification sent.'))
        else:
            self.stdout.write(self.style.ERROR('Slack notification failed (see logs).'))
