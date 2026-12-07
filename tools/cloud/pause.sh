#!/bin/bash
# Pause the run cleanly, as root:  /opt/clash/pause.sh "why"
#
# The same order as the 2026-11-23 pause on the Mac:
# 1. the watchdog first, or its next tick reads the stopped trainer as a fault and halts for good
#    (a benchmark in progress is killed with it: that 6-hour slot is lost, nothing else);
# 2. the trainer (SIGINT: it saves the checkpoint, about a second on the Mac);
# 3. the pause record, which adds this machine's training time to the 24-hour clock;
# 4. a final sync to S3, then an alert.
# Safe to run twice (spot notice, then the shutdown hook): each step skips what is already done.
# A spot notice leaves two minutes; steps 1-4 took well under one in the dry run.
set -u
WHY="${1:-paused by hand}"
. /etc/clash-cloud.env
export AWS_DEFAULT_REGION="$REGION"
exec 9>/run/clash-pause.lock; flock 9      # one pause at a time
cd "$REPO" || exit 1
systemctl stop clash-watchdog 2>/dev/null
WAS_RUNNING=0; systemctl is-active -q clash-trainer && WAS_RUNNING=1
systemctl stop clash-trainer 2>/dev/null   # SIGINT, TimeoutStopSec=90
AT=$(date +%s)
LOG=$(cat runs/minigiant_p2.current_log 2>/dev/null)
SAVED=$(grep -h "Checkpoint saved" "$LOG" 2>/dev/null | tail -1 | grep -o "episode [0-9]*")
if [ $WAS_RUNNING = 1 ]; then
    sudo -u ubuntu -H venv/bin/python runs/tools_scratch/phase2_watchdog.py --record-pause --at "$AT" --why "$WHY"
fi
TRAINED=$(sudo -u ubuntu -H venv/bin/python runs/tools_scratch/phase2_watchdog.py --trained-now --at "$AT")
UPDATES=$(sudo -u ubuntu -H venv/bin/python runs/tools_scratch/phase2_watchdog.py --updates-now)
/opt/clash/sync_state.sh final
aws sns publish --topic-arn "$TOPIC_ARN" --subject "clash: paused ($WHY)" \
    --message "Paused: $WHY. Last save: ${SAVED:-none found}. Phase-2 so far: $UPDATES updates (the 24-hour rule applies from 10,714), $(( TRAINED / 3600 )) h $(( TRAINED % 3600 / 60 )) min. State synced to s3://$BUCKET/state/." >/dev/null || true
