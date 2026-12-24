#!/bin/bash
# Container entrypoint: download model files from S3, then start the server.
# S3_BUCKET env var must be set (e.g. "tennis-predictor-models").
# AWS credentials come from the App Runner IAM role — no keys needed in env.

set -e

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# ── Pull models + data from S3 ──────────────────────────────────────────────
if [ -n "$S3_BUCKET" ]; then
    log "Downloading models from s3://$S3_BUCKET ..."

    aws s3 cp "s3://$S3_BUCKET/models/enhanced_atp_model.pkl" /app/predictor/models/ \
        --only-show-errors || { log "WARNING: ATP model download failed"; }

    aws s3 cp "s3://$S3_BUCKET/models/enhanced_wta_model.pkl" /app/predictor/models/ \
        --only-show-errors || { log "WARNING: WTA model download failed"; }

    aws s3 cp "s3://$S3_BUCKET/data/player_snapshot_atp.pkl" /app/data/ \
        --only-show-errors || { log "WARNING: ATP snapshot download failed"; }

    aws s3 cp "s3://$S3_BUCKET/data/player_snapshot_wta.pkl" /app/data/ \
        --only-show-errors || { log "WARNING: WTA snapshot download failed"; }

    aws s3 cp "s3://$S3_BUCKET/data/atp_processed.csv" /app/data/ \
        --only-show-errors || { log "WARNING: ATP CSV download failed"; }

    aws s3 cp "s3://$S3_BUCKET/data/wta_processed.csv" /app/data/ \
        --only-show-errors || { log "WARNING: WTA CSV download failed"; }

    log "S3 download complete."
else
    log "S3_BUCKET not set — skipping model download (local dev mode)"
fi

# ── Database migrations ───────────────────────────────────────────────────────
log "Running migrations..."
python manage.py migrate --noinput

# ── Start server ──────────────────────────────────────────────────────────────
log "Starting gunicorn..."
exec gunicorn \
    --bind 0.0.0.0:8000 \
    --workers 2 \
    --timeout 120 \
    tennis_predictor.wsgi:application
