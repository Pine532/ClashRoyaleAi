#!/bin/bash
# The phase-2 trainer under systemd (clash-trainer.service). The same pid-file and
# log-link convention as tools/mac_training.sh, whose `status` and `stop` the
# watchdog keeps calling. systemd starts it with SIGINT at its default, and
# stops it with SIGINT to this process only (KillMode=mixed), so a stop saves.
set -u
. /opt/clash/cloud.conf                   # CLOUD_TRAIN_ENV
. /etc/clash-cloud.env                    # REPO, REGION, ...; an instance value (the container test's) wins
cd "$REPO" || exit 1
CK="$REPO/runs/checkpoints/minigiant_p2_selfplay.pth"
# Without its checkpoint the trainer would start from scratch and delete its TensorBoard folder.
[ -s "$CK" ] || { echo "no checkpoint at $CK: refusing to start"; exit 1; }
set -a; . runs/minigiant_p2.env; set +a
export CLASH_DECK_POOL="$REPO/runs/pools/minigiant/batch_4.json" PYTHONDONTWRITEBYTECODE=1
for kv in $CLOUD_TRAIN_ENV; do export "$kv"; done
LOG="$REPO/runs/minigiant_p2_$(date +%Y%m%d-%H%M%S).log"
echo "$LOG" > runs/minigiant_p2.current_log
echo $$ > runs/minigiant_p2.pid
exec venv/bin/python -u python_ai/trainers/train_selfplay.py >> "$LOG" 2>&1
