#!/bin/bash
# Post today's top tennis picks to Slack.
# Scheduled at 7:00 AM daily (after daily_pipeline.sh has finished retraining).
#
# Cron entry:
#   0 7 * * * /Users/arnav/projects/tennis-predictor/scripts/fetch_daily_bets.sh

PROJ_DIR="/Users/arnav/projects/tennis-predictor"
LOG_FILE="$PROJ_DIR/logs/daily_bets.log"

mkdir -p "$PROJ_DIR/logs"
cd "$PROJ_DIR" || exit 1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Fetching daily bets..." >> "$LOG_FILE"
.venv/bin/python manage.py fetch_daily_bets >> "$LOG_FILE" 2>&1
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done." >> "$LOG_FILE"
