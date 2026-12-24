# predictor/notifier.py
"""
Post daily bet picks to Slack via an incoming webhook URL.
Requires env var: SLACK_WEBHOOK_URL
"""

import json
import logging
import urllib.request
from datetime import datetime

logger = logging.getLogger(__name__)


def post_to_slack(webhook_url: str, bets: list, date: datetime = None) -> bool:
    """
    Post a formatted bet summary to Slack.

    bets: list of dicts with keys:
        tour, player_1, player_2, tournament, surface,
        predicted_player, confidence, market_prob, edge, predicted_odd

    Returns True on success.
    """
    if date is None:
        date = datetime.now()
    date_str = date.strftime('%a %b %-d')

    if not bets:
        text = f":tennis: *No high-confidence picks today* — {date_str}"
        blocks = [{"type": "section", "text": {"type": "mrkdwn", "text": text}}]
    else:
        lines = [f":tennis: *Today's Top Tennis Picks — {date_str}*",
                 "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"]
        for i, bet in enumerate(bets, 1):
            tour_tag  = f"[{bet['tour'].upper()}]"
            matchup   = f"{bet['player_1']} vs {bet['player_2']}"
            context   = f"{bet['tournament']} · {bet['surface']}"
            conf_pct  = f"{bet['confidence']:.0f}%"
            mkt_pct   = f"{bet['market_prob']*100:.0f}%"
            edge_pct  = f"+{bet['edge']*100:.0f}%"
            odd_str   = f"{bet['predicted_odd']:.2f}"
            pick      = bet['predicted_player']

            lines.append(
                f"*{i}. {tour_tag} {pick}*  _vs {matchup.replace(pick, '').strip('vs ').strip()}_\n"
                f"   {context}\n"
                f"   Confidence: *{conf_pct}*  |  Market: {mkt_pct}  |  Edge: *{edge_pct}*  |  Odds: {odd_str}"
            )
            lines.append("")  # blank line between picks

        blocks = [{"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(lines)}}]

    payload = json.dumps({"blocks": blocks}).encode('utf-8')
    req = urllib.request.Request(
        webhook_url,
        data=payload,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                logger.info("Slack notification sent (%d picks)", len(bets))
                return True
            logger.error("Slack returned HTTP %d", resp.status)
            return False
    except Exception as e:
        logger.error("Slack notification failed: %s", e)
        return False
