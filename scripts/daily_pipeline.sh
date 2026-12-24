#!/bin/bash
# Daily pipeline: download fresh data, retrain models, rebuild player snapshot.
# Scheduled at 1:00 AM so models are ready when fetch_daily_bets fires at 7:00 AM.
#
# Cron entry:
#   0 1 * * * /Users/arnav/projects/tennis-predictor/scripts/daily_pipeline.sh

PROJ_DIR="/Users/arnav/projects/tennis-predictor"
LOG_FILE="$PROJ_DIR/logs/daily_pipeline.log"
PYTHON="$PROJ_DIR/.venv/bin/python"

mkdir -p "$PROJ_DIR/logs"
cd "$PROJ_DIR" || exit 1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"; }

# Keep Mac awake until 8am so the 7am fetch_daily_bets cron fires.
# caffeinate exits automatically after 7 hours (25200 seconds).
caffeinate -s -t 25200 &
CAFFEINATE_PID=$!
log "caffeinate started (PID $CAFFEINATE_PID) — Mac stays awake until ~8am"

log "========================================"
log "Daily pipeline starting"
log "========================================"

# Step 1: Download & preprocess Kaggle data + merge serve stats
# Failure here is non-fatal — we train on yesterday's data instead.
log "Step 1: download_and_preprocess"
if $PYTHON manage.py download_and_preprocess >> "$LOG_FILE" 2>&1; then
    log "Step 1: OK"
else
    log "Step 1: FAILED — continuing with existing data"
fi

# Step 2: Retrain all models (~15–20 min)
log "Step 2: train_models"
if $PYTHON manage.py train_models >> "$LOG_FILE" 2>&1; then
    log "Step 2: OK"
else
    log "Step 2: FAILED — aborting pipeline"
    exit 1
fi

# Step 3: Rebuild player snapshot for O(1) inference
log "Step 3: compute_player_snapshot"
if $PYTHON manage.py compute_player_snapshot >> "$LOG_FILE" 2>&1; then
    log "Step 3: OK"
else
    log "Step 3: FAILED — aborting pipeline"
    exit 1
fi

# Step 4a: Upload fresh models to GitHub Release (free — keeps cloud Actions up to date)
# Requires: gh auth login (one-time setup, run in terminal: gh auth login)
if command -v gh &>/dev/null && gh auth status &>/dev/null 2>&1; then
    log "Step 4a: uploading models to GitHub Release 'models-latest'"
    if gh release upload models-latest \
            "$PROJ_DIR/predictor/models/enhanced_atp_model.pkl" \
            "$PROJ_DIR/predictor/models/enhanced_wta_model.pkl" \
            "$PROJ_DIR/data/player_snapshot_atp.pkl" \
            "$PROJ_DIR/data/player_snapshot_wta.pkl" \
            "$PROJ_DIR/data/atp_processed.csv" \
            "$PROJ_DIR/data/wta_processed.csv" \
            --clobber >> "$LOG_FILE" 2>&1; then
        log "Step 4a: OK — GitHub Actions will use these models"
    else
        log "Step 4a: FAILED — GitHub Actions will use last uploaded models"
    fi
else
    log "Step 4a: gh CLI not logged in — skipping GitHub Release upload"
fi

# Step 4b: Upload fresh models + data to S3 (if S3_BUCKET is set)
# This makes the updated models available to the cloud web server.
if [ -n "$S3_BUCKET" ]; then
    log "Step 4: uploading models to s3://$S3_BUCKET"
    if aws s3 cp "$PROJ_DIR/predictor/models/enhanced_atp_model.pkl" "s3://$S3_BUCKET/models/" \
            --only-show-errors >> "$LOG_FILE" 2>&1 \
        && aws s3 cp "$PROJ_DIR/predictor/models/enhanced_wta_model.pkl" "s3://$S3_BUCKET/models/" \
            --only-show-errors >> "$LOG_FILE" 2>&1 \
        && aws s3 cp "$PROJ_DIR/data/player_snapshot_atp.pkl" "s3://$S3_BUCKET/data/" \
            --only-show-errors >> "$LOG_FILE" 2>&1 \
        && aws s3 cp "$PROJ_DIR/data/player_snapshot_wta.pkl" "s3://$S3_BUCKET/data/" \
            --only-show-errors >> "$LOG_FILE" 2>&1 \
        && aws s3 cp "$PROJ_DIR/data/atp_processed.csv" "s3://$S3_BUCKET/data/" \
            --only-show-errors >> "$LOG_FILE" 2>&1 \
        && aws s3 cp "$PROJ_DIR/data/wta_processed.csv" "s3://$S3_BUCKET/data/" \
            --only-show-errors >> "$LOG_FILE" 2>&1; then
        log "Step 4: OK"
    else
        log "Step 4: FAILED — models may be stale on cloud server"
    fi
else
    log "Step 4: S3_BUCKET not set — skipping upload (local only mode)"
fi

log "========================================"
log "Pipeline complete"
log "========================================"
