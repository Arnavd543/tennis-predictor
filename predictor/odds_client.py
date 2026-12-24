# predictor/odds_client.py
"""
Fetch today's ATP/WTA matches + odds from The Odds API and normalize them
into the format expected by predict_atp/wta_winner_with_confidence().

Requires env var: ODDS_API_KEY (free tier at the-odds-api.com, 500 req/month)
"""

import json
import logging
import math
import urllib.request
import urllib.parse
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

_BASE_URL = 'https://api.the-odds-api.com/v4/sports'

# ── Surface inference ──────────────────────────────────────────────────────────

_CLAY_KEYWORDS = {
    'roland garros', 'french open', 'madrid', 'monte carlo', 'barcelona',
    'rome', 'italian', 'hamburg', 'geneva', 'lyon', 'estoril', 'bastad',
    'gstaad', 'umag', 'kitzbuhel', 'cordoba', 'santiago', 'buenos aires',
    'rio', 'marrakech', 'casablanca', 'bucharest', 'istanbul', 'munich',
}

_GRASS_KEYWORDS = {
    'wimbledon', "queen's club", 'queens club', 'halle', 's-hertogenbosch',
    'hertogenbosch', 'eastbourne', 'nottingham', 'birmingham', 'bad homburg',
}


def infer_surface(event_name: str) -> str:
    name = event_name.lower()
    for kw in _CLAY_KEYWORDS:
        if kw in name:
            return 'Clay'
    for kw in _GRASS_KEYWORDS:
        if kw in name:
            return 'Grass'
    return 'Hard'


# ── Series inference ───────────────────────────────────────────────────────────

_GRAND_SLAMS = {'roland garros', 'french open', 'wimbledon', 'us open',
                'australian open'}
_MASTERS = {'madrid', 'monte carlo', 'rome', 'italian', 'canadian',
            'rogers cup', 'cincinnati', 'western & southern', 'shanghai',
            'paris masters', 'paris bercy', 'miami', 'indian wells',
            'masters 1000'}


def infer_series(event_name: str) -> str:
    name = event_name.lower()
    if any(gs in name for gs in _GRAND_SLAMS):
        return 'Grand Slam'
    if any(m in name for m in _MASTERS):
        return 'Masters 1000'
    return 'ATP500'


def is_grand_slam(event_name: str) -> bool:
    return any(gs in event_name.lower() for gs in _GRAND_SLAMS)


# ── Player name conversion ────────────────────────────────────────────────────

def full_name_to_kaggle(name: str) -> str:
    """
    Convert Odds API full name to Kaggle abbreviated format.

    "Novak Djokovic"          -> "Djokovic N."
    "Carlos Alcaraz"          -> "Alcaraz C."
    "Botic van de Zandschulp" -> "Van De Zandschulp B."
    "Felix Auger-Aliassime"   -> "Auger-Aliassime F."
    "Jan-Lennard Struff"      -> "Struff J."
    """
    name = name.strip()
    parts = name.split(' ', 1)
    if len(parts) == 1:
        return name  # can't parse; return as-is

    first_name, last_name = parts[0], parts[1]
    # First initial: first character of first_name (handles "Jan-Lennard" → "J")
    initial = first_name[0].upper()
    # Title-case last name (handles "van de Zandschulp" → "Van De Zandschulp")
    last_title = last_name.title()
    return f"{last_title} {initial}."


# ── Odds extraction ───────────────────────────────────────────────────────────

def _best_odds_for_players(bookmakers: list, p1_full: str, p2_full: str):
    """
    Return (best_odd_p1, best_odd_p2) across all bookmakers.
    'Best' = highest decimal odd (most favourable to bettor).
    Returns None for a player if no valid odd >= 1.01 was found.
    """
    best1, best2 = None, None
    for bm in bookmakers:
        for market in bm.get('markets', []):
            if market.get('key') != 'h2h':
                continue
            for outcome in market.get('outcomes', []):
                oname = outcome.get('name', '')
                try:
                    price = float(outcome.get('price'))
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(price) or price < 1.01:
                    continue
                if oname == p1_full:
                    best1 = price if best1 is None else max(best1, price)
                elif oname == p2_full:
                    best2 = price if best2 is None else max(best2, price)
    return best1, best2


# ── Sport key discovery ───────────────────────────────────────────────────────

def _get_active_sport_keys(api_key: str, tour: str) -> list:
    """
    Return all active Odds API sport keys for a given tour prefix.
    The API uses per-tournament keys like 'tennis_atp_wimbledon' rather than
    a single 'tennis_atp' key.
    """
    params = urllib.parse.urlencode({'apiKey': api_key})
    url = f'{_BASE_URL}/?{params}'
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'tennis-predictor/1.0'})
        with urllib.request.urlopen(req, timeout=20) as resp:
            sports = json.loads(resp.read().decode('utf-8'))
    except Exception as e:
        logger.error("Odds API sports list failed: %s", e)
        return []

    prefix = f'tennis_{tour}_'
    return [
        s['key'] for s in sports
        if s.get('key', '').startswith(prefix) and s.get('active')
    ]


# ── Main fetch ────────────────────────────────────────────────────────────────

def _fetch_sport_matches(sport_key: str, api_key: str, tour: str) -> list:
    """Fetch all events for one sport_key and return normalized match dicts."""
    params = urllib.parse.urlencode({
        'apiKey':      api_key,
        'regions':     'eu',
        'markets':     'h2h',
        'oddsFormat':  'decimal',
        'dateFormat':  'iso',
    })
    url = f'{_BASE_URL}/{sport_key}/odds/?{params}'

    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'tennis-predictor/1.0'})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode('utf-8'))
    except Exception as e:
        logger.error("Odds API fetch failed for %s: %s", sport_key, e)
        return []

    matches = []
    for event in data:
        try:
            p1_full    = event['home_team']
            p2_full    = event['away_team']
            tournament = event.get('sport_title', sport_key)

            commence_str = event.get('commence_time', '')
            commence = datetime.fromisoformat(commence_str.replace('Z', '+00:00'))

            odd_1, odd_2 = _best_odds_for_players(
                event.get('bookmakers', []), p1_full, p2_full
            )
            if odd_1 is None or odd_2 is None:
                logger.warning(
                    "Skipping event %s vs %s in %s: missing valid h2h odds (odd_1=%s, odd_2=%s)",
                    p1_full, p2_full, sport_key, odd_1, odd_2,
                )
                continue

            matches.append({
                'player_1':      full_name_to_kaggle(p1_full),
                'player_2':      full_name_to_kaggle(p2_full),
                'player_1_full': p1_full,
                'player_2_full': p2_full,
                'odd_1':         odd_1,
                'odd_2':         odd_2,
                'tournament':    tournament,
                'surface':       infer_surface(tournament),
                'series':        infer_series(tournament),
                'best_of':       5 if (tour.lower() == 'atp' and is_grand_slam(tournament)) else 3,
                'commence_time': commence,
                'tour':          tour,
            })
        except Exception as e:
            logger.warning("Skipping malformed event in %s: %s", sport_key, e)
            continue

    return matches


def fetch_today_matches(tour: str, api_key: str) -> list:
    """
    Fetch upcoming matches for 'atp' or 'wta' from The Odds API.
    Discovers all active per-tournament sport keys (e.g. 'tennis_atp_wimbledon')
    and aggregates matches across all of them.

    Returns list of dicts:
        player_1, player_2  — Kaggle-format abbreviated names
        odd_1, odd_2        — best decimal odds across bookmakers
        tournament          — event title from API
        surface             — inferred surface string
        series              — inferred series string
        best_of             — 5 for Grand Slams, 3 otherwise
        commence_time       — datetime (UTC)
        tour                — 'atp' or 'wta'
    """
    sport_keys = _get_active_sport_keys(api_key, tour)
    if not sport_keys:
        logger.info("No active %s tournaments found in Odds API.", tour.upper())
        return []

    logger.info("Active %s tournaments: %s", tour.upper(), sport_keys)

    all_matches = []
    for sk in sport_keys:
        all_matches.extend(_fetch_sport_matches(sk, api_key, tour))

    return all_matches
