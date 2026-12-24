# Tennis Predictor — Technical Reference

## Project Overview
Django 5.2 web application predicting ATP/WTA tennis match outcomes using a
5-model weighted ensemble (XGBoost + LightGBM + CatBoost + RandomForest + ExtraTrees).
Predictions use 43 engineered features over 100K+ historical matches.

**Current accuracy (2024-2025 test set, 49 features)**:
- ATP: 68.2%
- WTA: 68.3%

---

## Code Structure

```
predictor/
  features.py          Feature engineering (all add_*() functions, feature_engineer,
                        get_all_feature_columns). Does NOT import from ml_utils.
  training.py          Training pipeline (tune_hyperparameters, train_atp/wta/all_models).
                        Uses lazy imports from ml_utils inside function bodies to break
                        the circular import ml_utils → training → ml_utils.
  ml_utils.py          Lean core (load_processed_csv, WeightedEnsemble, re-exports).
                        WeightedEnsemble MUST stay here — pkl files reference
                        predictor.ml_utils.WeightedEnsemble.
  predictor_utils.py   Inference path. Tries O(1) snapshot fast path, falls back to
                        full CSV walk (2-5 s) if snapshot missing or unknown player.
  health.py            Health-check endpoint (/health, /health/ready, /health/live).
  views.py             ~100 lines. predict_view extracts form params, calls
                        predict_atp/wta_winner_with_confidence, saves PredictionRequest.
  urls.py              2 routes: home + predict.
  odds_client.py       Fetch today's ATP/WTA matches + odds from The Odds API.
                        full_name_to_kaggle(), infer_surface(), fetch_today_matches().
  notifier.py          Post pick summary to Slack webhook. post_to_slack().
  management/commands/
    download_and_preprocess.py  Download Kaggle + Sackmann data; save processed CSVs.
    train_models.py             Calls train_all_models().
    compute_player_snapshot.py  Build O(1) player state snapshot from match history.
    fetch_daily_bets.py         Fetch today's matches, run predictions, post top picks to Slack.
  models/              enhanced_atp_model.pkl, enhanced_wta_model.pkl (~700 MB / ~480 MB)
  tests/               test_features.py, test_inference.py, test_encodings.py (28 tests)

data/
  atp_processed.csv    Kaggle ATP data + Sackmann serve stats (if downloaded)
  wta_processed.csv    Kaggle WTA data + Sackmann serve stats (if downloaded)
  player_snapshot_atp.pkl  Per-player state for O(1) inference
  player_snapshot_wta.pkl
```

---

## Feature Groups (49 total from get_all_feature_columns())

| Group | Count | Key features |
|-------|-------|-------------|
| Basic | 15 | rank_diff, surface_enc, year, month, odd_diff, pts_diff, best_of, series_enc, tournament_enc, round_enc, elo_diff, surf_elo_diff, h2h_diff, surf_h2h_diff, rank_trend_diff |
| Form | 7 | streak_diff, form_diff_10, exp_form_diff, form_diff_30d, surface_form_diff, tournament_form_diff, gs_form_diff |
| Advanced Elo | 5 | tournament_elo_diff, round_elo_diff, opponent_tier_elo_diff, recent_elo_diff, clutch_elo_diff |
| Set intel | 5 | deciding_set_diff, comeback_diff, dominant_diff, tiebreak_rate_diff, recent_games_diff |
| Market | 6 | market_confidence, p1_favorite, odds_spread, market_rank_agree, market_surprise, upset_potential |
| Context | 5 | is_grand_slam, is_masters, round_importance, rest_advantage, transition_advantage |
| Serve/return | 6 | spw_diff, rpw_diff, first_serve_pct_diff, bp_save_rate_diff, ace_rate_diff, service_hold_diff |

---

## Inference Path

**Fast path** (O(1), ~0.8 s): requires snapshot files to exist.
1. Load `data/player_snapshot_{tour}.pkl` (cached at module level after first load).
2. Look up both players' precomputed state (Elo, form, H2H, set history, last match date).
3. Build the 49-feature vector directly; call model.predict_proba().

**Slow path** (O(n), ~30 s): always correct, used when:
- Snapshot not generated yet (run `compute_player_snapshot` after training).
- Player not found in snapshot (new player or name mismatch).

Snapshot is built by `compute_player_snapshot.py` which mirrors `features.py` logic
exactly (same Elo K=20, same window sizes, same LabelEncoder fit). LabelEncoder
classes are stored in the snapshot pkl for consistent categorical encoding.

**Important**: player names must match the Kaggle CSV format (e.g., "Djokovic N.",
"Nadal R.") — NOT full names. This is what users enter in the form.

---

## Management Commands

```bash
# Download and preprocess data (Kaggle + optional Match Charting serve stats)
.venv/bin/python manage.py download_and_preprocess
.venv/bin/python manage.py download_and_preprocess --skip-serve-stats   # fast
.venv/bin/python manage.py download_and_preprocess --serve-stats-only   # re-merge only

# Train models (~15 min with RandomizedSearch n_iter=30 per model)
.venv/bin/python manage.py train_models

# Build player snapshot for fast inference (run after every retrain)
.venv/bin/python manage.py compute_player_snapshot

# Fetch today's matches, predict, post top picks to Slack (requires ODDS_API_KEY + SLACK_WEBHOOK_URL)
.venv/bin/python manage.py fetch_daily_bets
.venv/bin/python manage.py fetch_daily_bets --dry-run                   # print to stdout, no Slack post
.venv/bin/python manage.py fetch_daily_bets --min-confidence 65 --min-edge 8 --max-bets 3

# Run tests (28 tests, ~1.5 s)
.venv/bin/python manage.py test predictor.tests
```

### Daily automation (cron)
```cron
0 7 * * * cd /Users/arnav/projects/tennis-predictor && .venv/bin/python manage.py fetch_daily_bets >> logs/daily_bets.log 2>&1
```

---

## Training Details

`tune_hyperparameters()` in `training.py`:
- Searches 30 random configurations each for XGB and LGB (was 108 exhaustive — 72% faster).
- Fixed CatBoost grid (8 configs), fixed RF/ET grid (2 configs each).
- Dirichlet weight search (200 trials) for the 5-model ensemble.
- Temporal split: train 2010-2023 / val early-2024 / test mid-2024+.

Latest ensemble weights:
- ATP: cat=0.33, et=0.28, rf=0.21, xgb=0.11, lgb=0.08
- WTA: xgb=0.30, cat=0.58, rf=0.09, lgb=0.01, et=0.03

`WeightedEnsemble` must stay at MODULE LEVEL in ml_utils.py — pickle serialization
requires it at `predictor.ml_utils.WeightedEnsemble`.

---

## Serve Features (active, Match Charting data source)

`add_serve_rolling_features()` in `features.py` is wired into `feature_engineer()` and
the 6 serve columns are in `get_all_feature_columns()`. Data source is the local
Match Charting Project at `/Users/arnav/projects/tennis_MatchChartingProject`.

Coverage: ~6% of ATP matches, ~5.7% of WTA matches (major tournaments only — Grand
Slams, Masters). This is sufficient for top players who appear most in the test set.

When no serve data exists for a player (all history is uncharted), serve features
fall back to 0.0 — no worse than baseline.

Data source notes:
- Original plan was Jeff Sackmann's tennis_atp/tennis_wta GitHub repos (now deleted).
- Match Charting Project (`JeffSackmann/tennis_MatchChartingProject`) is what's
  available locally. It has shot-by-shot charted matches with per-match serve stats.
- Join key: (date YYYYMMDD, frozenset of last names). Last name extracted as:
  - Charting full name "Jesper De Jong" → split(' ', 1)[1] → "de jong"
  - Kaggle abbreviated "De Jong J." → rsplit(' ', 1)[0] → "de jong"
- To refresh after new data: run `python manage.py download_and_preprocess --serve-stats-only`

The snapshot also tracks rolling serve stats per player (last 10 charted matches).
`_build_vector_from_snapshot` reads `s['serve_roll']` for the 6 serve features.

---

## Key Bugs Fixed (June 2026)

1. **VarianceThreshold not persisted** — was fitted at training but not saved, causing
   WTA inference shape mismatch. Fixed by removing it entirely.
2. **series_str NameError** — initialized outside ATP if-block in views.py.
3. **Dummy Score bias** — changed `'Score': '6-4 6-2'` to `'Score': ''` in synthetic row.
4. **Dead code** — ~300 lines removed from views.py (Elo/H2H helpers, 8 dead mappings,
   13-feature vector that was computed but never passed to predictor).
5. **AWS deploy wait loop** — `aws apprunner wait service-updated` (non-existent) replaced
   with polling loop checking `Service.Status == RUNNING`.
6. **basic_atp/basic_wta keys** — removed from health.py after basic model support removed.

---

## Deployment

**Local (current):** All training and notifications run on Mac via cron.
- 1am: `scripts/daily_pipeline.sh` — download data, retrain, rebuild snapshot, upload to S3
- 7am: `scripts/fetch_daily_bets.sh` — fetch odds, predict, post to Slack

**Cloud (web UI on AWS App Runner):**
- Model files (1.2 GB) stored on S3 (`S3_BUCKET` env var, e.g. `tennis-predictor-models-{account_id}`)
- Container downloads models from S3 at startup via `scripts/entrypoint.sh`
- Daily pipeline uploads fresh models to S3 after retraining (Step 4 in `daily_pipeline.sh`)
- GitHub Actions deploys to App Runner on push to main (`.github/workflows/deploy.yml`)
- One-time AWS setup: `bash scripts/aws_setup.sh` (needs `aws configure` first)

**GitHub Secrets required for deploy.yml:**
- `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `APP_RUNNER_ARN`

**App Runner env vars:**
- `S3_BUCKET`, `SECRET_KEY`, `DEBUG=False`, `ALLOWED_HOSTS`, `ODDS_API_KEY`, `SLACK_WEBHOOK_URL`

**Status: web app not yet deployed** — run `aws_setup.sh` to complete cloud setup.

---

## Changes History

| Date | Change | Files |
|------|--------|-------|
| Jun 2026 | Daily best bets: fetch_daily_bets command, odds_client.py, notifier.py | odds_client.py, notifier.py, fetch_daily_bets.py |
| Jun 2026 | Serve features active (Match Charting, 6 features, 49 total) | features.py, predictor_utils.py, compute_player_snapshot.py |
| Jun 2026 | Player snapshot + O(1) inference | compute_player_snapshot.py, predictor_utils.py |
| Jun 2026 | 28 tests | predictor/tests/ |
| Jun 2026 | Split ml_utils → features.py + training.py | ml_utils.py, features.py, training.py |
| Jun 2026 | RandomizedSearch (30 iter vs 108 exhaustive) | training.py |
| Jun 2026 | Debloat + bug fixes (Phase 1-2) | views.py, predictor_utils.py, ml_utils.py |
| Jun 2026 | Sackmann download pipeline | download_and_preprocess.py |
