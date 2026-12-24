# predictor/management/commands/download_and_preprocess.py

import os
import pandas as pd
from django.core.management.base import BaseCommand

try:
    import kaggle
    KAGGLE_AVAILABLE = True
except ImportError:
    KAGGLE_AVAILABLE = False

try:
    import kagglehub
    KAGGLEHUB_AVAILABLE = True
except ImportError:
    KAGGLEHUB_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Column definitions
# ─────────────────────────────────────────────────────────────────────────────

# Output serve-stat column names in the processed CSV (p1 and p2 versions)
P1_STAT_COLS = [
    'p1_ace', 'p1_df', 'p1_svpt', 'p1_1stIn', 'p1_1stWon', 'p1_2ndWon',
    'p1_SvGms', 'p1_bpSaved', 'p1_bpFaced',
]
P2_STAT_COLS = [
    'p2_ace', 'p2_df', 'p2_svpt', 'p2_1stIn', 'p2_1stWon', 'p2_2ndWon',
    'p2_SvGms', 'p2_bpSaved', 'p2_bpFaced',
]

# Match Charting overview col → our internal stat name
# p_SvGms is not available in Match Charting data; it stays NaN.
_CHARTING_COL_MAP = {
    'aces':       'ace',
    'dfs':        'df',
    'serve_pts':  'svpt',
    'first_in':   '1stIn',
    'first_won':  '1stWon',
    'second_won': '2ndWon',
    'bk_pts':     'bpFaced',
    'bp_saved':   'bpSaved',
}

# Maps p1_*/p2_* output col to internal stat name (None = not available → NaN)
_P_COL_TO_STAT = {
    'p1_ace': 'ace', 'p1_df': 'df', 'p1_svpt': 'svpt',
    'p1_1stIn': '1stIn', 'p1_1stWon': '1stWon', 'p1_2ndWon': '2ndWon',
    'p1_SvGms': None,   'p1_bpSaved': 'bpSaved', 'p1_bpFaced': 'bpFaced',
    'p2_ace': 'ace', 'p2_df': 'df', 'p2_svpt': 'svpt',
    'p2_1stIn': '1stIn', 'p2_1stWon': '1stWon', 'p2_2ndWon': '2ndWon',
    'p2_SvGms': None,   'p2_bpSaved': 'bpSaved', 'p2_bpFaced': 'bpFaced',
}


# ─────────────────────────────────────────────────────────────────────────────
# Name helpers
# ─────────────────────────────────────────────────────────────────────────────

def _last_from_full(name: str) -> str:
    """'Novak Djokovic' → 'djokovic'  |  'Jesper De Jong' → 'de jong'"""
    parts = str(name).strip().split(' ', 1)
    return parts[1].lower().strip() if len(parts) > 1 else name.lower().strip()


def _last_from_kaggle(name: str) -> str:
    """'Djokovic N.' → 'djokovic'  |  'De Jong J.' → 'de jong'"""
    parts = str(name).strip().rsplit(' ', 1)
    return parts[0].lower().strip() if len(parts) > 1 else name.lower().strip()


# ─────────────────────────────────────────────────────────────────────────────
# Match Charting serve-stat loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_charting_serve_stats(charting_dir: str, gender: str, stdout):
    """
    Load per-match serve stats from the Match Charting Project local directory.

    gender: 'm' (ATP) or 'w' (WTA)

    Returns a dict:
        {(date_yyyymmdd_str, frozenset({last1, last2})) → {last_name: stat_dict}}
    """
    matches_path = os.path.join(charting_dir, f'charting-{gender}-matches.csv')
    overview_path = os.path.join(charting_dir, f'charting-{gender}-stats-Overview.csv')

    if not os.path.exists(matches_path) or not os.path.exists(overview_path):
        stdout.write(
            f'  Match Charting {gender} files not found in {charting_dir} — skipping serve stats.'
        )
        return {}

    matches = pd.read_csv(matches_path)
    overview = pd.read_csv(overview_path)

    # Keep only Total-set rows
    overview = overview[overview['set'] == 'Total'].copy()

    # Join to get dates and player names
    date_cols = ['match_id', 'Player 1', 'Player 2', 'Date']
    merged = overview.merge(matches[date_cols], on='match_id', how='inner')

    # Drop rows with non-numeric dates (malformed entries)
    merged = merged[merged['Date'].apply(lambda x: str(x).isdigit())].copy()

    stdout.write(
        f'  Match Charting {gender}: loaded {len(merged)} player-match rows '
        f'({merged["match_id"].nunique()} unique matches)'
    )

    # Rename charting columns to internal stat names
    merged = merged.rename(columns=_CHARTING_COL_MAP)

    lookup: dict = {}
    stat_cols = list(_CHARTING_COL_MAP.values())

    for _, row in merged.iterrows():
        date_str = str(row['Date']).zfill(8)
        p1_last = _last_from_full(str(row['Player 1']))
        p2_last = _last_from_full(str(row['Player 2']))
        player_last = _last_from_full(str(row['player']))

        key = (date_str, frozenset([p1_last, p2_last]))
        if key not in lookup:
            lookup[key] = {}

        stats = {s: row[s] for s in stat_cols if s in row.index}
        lookup[key][player_last] = stats

    stdout.write(f'  Match Charting {gender} lookup: {len(lookup)} match keys built.')
    return lookup


def _merge_charting(kaggle_df: pd.DataFrame, charting_lookup: dict, stdout) -> pd.DataFrame:
    """
    Left-join Match Charting serve stats onto kaggle_df.
    Assigns p1_*/p2_* columns; SvGms remains NaN (not in charting data).
    """
    for col in P1_STAT_COLS + P2_STAT_COLS:
        kaggle_df[col] = float('nan')

    if not charting_lookup:
        stdout.write('  No Match Charting data available; serve stat columns will be NaN.')
        return kaggle_df

    matched = 0
    total = len(kaggle_df)

    for idx, krow in kaggle_df.iterrows():
        try:
            date = pd.to_datetime(krow['Date'])
            date_str = date.strftime('%Y%m%d')
            p1_last = _last_from_kaggle(str(krow['Player_1']))
            p2_last = _last_from_kaggle(str(krow['Player_2']))
        except Exception:
            continue

        key = (date_str, frozenset([p1_last, p2_last]))
        match_stats = charting_lookup.get(key)
        if match_stats is None:
            continue

        matched += 1

        # Assign p1 stats — find by last name
        p1_stats = match_stats.get(p1_last) or {}
        p2_stats = match_stats.get(p2_last) or {}

        for col in P1_STAT_COLS:
            stat = _P_COL_TO_STAT[col]
            if stat and stat in p1_stats:
                kaggle_df.at[idx, col] = p1_stats[stat]

        for col in P2_STAT_COLS:
            stat = _P_COL_TO_STAT[col]
            if stat and stat in p2_stats:
                kaggle_df.at[idx, col] = p2_stats[stat]

    pct = 100.0 * matched / total if total > 0 else 0.0
    stdout.write(f'  Charting merge: {matched}/{total} rows matched ({pct:.1f}% coverage).')
    return kaggle_df


# ─────────────────────────────────────────────────────────────────────────────
# Management command
# ─────────────────────────────────────────────────────────────────────────────

class Command(BaseCommand):
    help = (
        'Download and preprocess ATP & WTA tennis match data from Kaggle, '
        'then merge Match Charting Project serve stats.'
    )

    def add_arguments(self, parser):
        parser.add_argument(
            '--skip-serve-stats',
            action='store_true',
            default=False,
            help='Skip the serve-stats merge step (fast testing, no charting data needed)',
        )
        parser.add_argument(
            '--serve-stats-only',
            action='store_true',
            default=False,
            help=(
                'Skip the Kaggle download and only re-run the charting merge '
                'against already-existing atp_processed.csv / wta_processed.csv'
            ),
        )
        parser.add_argument(
            '--charting-dir',
            default='/Users/arnav/projects/tennis_MatchChartingProject',
            help='Path to the local Match Charting Project directory',
        )
        # Legacy aliases kept for backwards compat
        parser.add_argument('--skip-sackmann', action='store_true', default=False)
        parser.add_argument('--sackmann-only', action='store_true', default=False)

    def handle(self, *args, **options):
        skip_serve = options['skip_serve_stats'] or options['skip_sackmann']
        serve_only = options['serve_stats_only'] or options['sackmann_only']
        charting_dir = options['charting_dir']

        atp_dataset = 'dissfya/atp-tennis-2000-2023daily-pull'
        wta_dataset = 'dissfya/wta-tennis-2007-2023-daily-update'

        data_dir = os.path.join(os.getcwd(), 'data')
        os.makedirs(data_dir, exist_ok=True)

        atp_outpath = os.path.join(data_dir, 'atp_processed.csv')
        wta_outpath = os.path.join(data_dir, 'wta_processed.csv')

        # ── 1) Kaggle download + preprocessing ────────────────────────────
        if not serve_only:
            if KAGGLE_AVAILABLE:
                self.stdout.write('Downloading ATP dataset via Kaggle CLI...')
                kaggle.api.dataset_download_files(atp_dataset, path=data_dir, unzip=True)
                self.stdout.write('ATP download complete.')

                self.stdout.write('Downloading WTA dataset via Kaggle CLI...')
                kaggle.api.dataset_download_files(wta_dataset, path=data_dir, unzip=True)
                self.stdout.write('WTA download complete.')

            elif KAGGLEHUB_AVAILABLE:
                self.stdout.write('Downloading ATP dataset via kagglehub...')
                kagglehub.dataset_download(atp_dataset, output_path=data_dir)

                self.stdout.write('Downloading WTA dataset via kagglehub...')
                kagglehub.dataset_download(wta_dataset, output_path=data_dir)

            else:
                self.stdout.write(self.style.ERROR(
                    'ERROR: Neither kaggle nor kagglehub is installed. '
                    'Please install one of them.'
                ))
                return

            atp_csv = os.path.join(data_dir, 'atp_tennis.csv')
            wta_csv = os.path.join(data_dir, 'wta.csv')

            if not os.path.exists(atp_csv):
                self.stdout.write(self.style.ERROR(f'Expected file not found: {atp_csv}'))
                return
            if not os.path.exists(wta_csv):
                self.stdout.write(self.style.ERROR(f'Expected file not found: {wta_csv}'))
                return

            self.stdout.write('Loading and preprocessing ATP CSV...')
            atp_df = pd.read_csv(atp_csv, parse_dates=['Date'])
            atp_columns = [
                'Tournament', 'Date', 'Series', 'Court', 'Surface', 'Round',
                'Best of', 'Player_1', 'Player_2', 'Winner',
                'Rank_1', 'Rank_2', 'Pts_1', 'Pts_2', 'Odd_1', 'Odd_2', 'Score',
            ]
            try:
                atp_df = atp_df[atp_columns].dropna()
            except KeyError as e:
                self.stdout.write(self.style.ERROR(f'ATP missing columns: {e}'))
                return

            self.stdout.write('Loading and preprocessing WTA CSV...')
            wta_df = pd.read_csv(wta_csv, parse_dates=['Date'])
            wta_columns = [
                'Tournament', 'Date', 'Court', 'Surface', 'Round',
                'Best of', 'Player_1', 'Player_2', 'Winner',
                'Rank_1', 'Rank_2', 'Pts_1', 'Pts_2', 'Odd_1', 'Odd_2', 'Score',
            ]
            try:
                wta_df = wta_df[wta_columns].dropna()
            except KeyError as e:
                self.stdout.write(self.style.ERROR(f'WTA missing columns: {e}'))
                return

        else:
            self.stdout.write('--serve-stats-only: loading existing processed CSVs...')
            for path in (atp_outpath, wta_outpath):
                if not os.path.exists(path):
                    self.stdout.write(self.style.ERROR(
                        f'--serve-stats-only requires {path} to exist. '
                        'Run without that flag first to build the processed CSVs.'
                    ))
                    return

            atp_df = pd.read_csv(atp_outpath, parse_dates=['Date'])
            wta_df = pd.read_csv(wta_outpath, parse_dates=['Date'])

            # Drop any stale serve stat columns so we re-merge fresh
            for df in (atp_df, wta_df):
                stale = [c for c in P1_STAT_COLS + P2_STAT_COLS if c in df.columns]
                if stale:
                    df.drop(columns=stale, inplace=True)

        # ── 2) Serve stats merge ───────────────────────────────────────────
        if skip_serve:
            self.stdout.write('--skip-serve-stats: skipping serve stats merge.')
            for col in P1_STAT_COLS + P2_STAT_COLS:
                atp_df[col] = float('nan')
                wta_df[col] = float('nan')
        else:
            self.stdout.write(f'Loading Match Charting ATP serve stats from {charting_dir}...')
            atp_lookup = _load_charting_serve_stats(charting_dir, 'm', self.stdout)

            self.stdout.write(f'Loading Match Charting WTA serve stats from {charting_dir}...')
            wta_lookup = _load_charting_serve_stats(charting_dir, 'w', self.stdout)

            self.stdout.write('Merging serve stats into ATP data...')
            atp_df = _merge_charting(atp_df, atp_lookup, self.stdout)

            self.stdout.write('Merging serve stats into WTA data...')
            wta_df = _merge_charting(wta_df, wta_lookup, self.stdout)

        # ── 3) Save ────────────────────────────────────────────────────────
        atp_df.to_csv(atp_outpath, index=False)
        self.stdout.write(f'ATP complete. Saved to {atp_outpath} ({len(atp_df)} rows)')

        wta_df.to_csv(wta_outpath, index=False)
        self.stdout.write(f'WTA complete. Saved to {wta_outpath} ({len(wta_df)} rows)')

        self.stdout.write(self.style.SUCCESS('Data preprocessing finished.'))
