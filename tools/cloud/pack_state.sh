#!/bin/bash
# On the Mac: upload the paused phase-2 run to S3 for the cloud instance, plus these scripts.
#
#   tools/cloud/pack_state.sh            check, then upload (S3 storage and requests only: cents)
#   tools/cloud/pack_state.sh --dry-run  check and list what would go, upload nothing
#   tools/cloud/pack_state.sh --to-dir D the same into a local folder laid out like the bucket
#                                        (the container test's stand-in for S3; no AWS needed)
#
# Refuses unless the run is paused: no trainer, no watchdog, and a pause record
# in the watchdog state (the training-time clock). Writes MANIFEST.json last, so
# an instance never sees a half-uploaded state as complete. Needs the AWS CLI
# and ~/.clash-cloud from aws_setup.sh init.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
. "$HERE/cloud.conf"
DRY=0; LOCAL=""
case "${1:-}" in --dry-run) DRY=1;; --to-dir) LOCAL="${2:?folder}";; esac
[ -n "$LOCAL" ] || . "$HOME/.clash-cloud"  # BUCKET, REGION, TOPIC_ARN
cd "$REPO"

if pgrep -f "trainers/train_selfplay.py|phase2_watchdog.py|trainers/train.py" >/dev/null; then
    echo "refusing: a trainer or the watchdog is running here; pause first (RESUME note in runs/HOURLY_STATUS.md)"; exit 1
fi
venv/bin/python - <<'EOF'
import json, sys
s = json.load(open("runs/minigiant_p2.watchdog.json"))
if s.get("halted"):
    sys.exit("refusing: the watchdog state is halted (a fault); look at it before moving the run")
if not s.get("paused"):
    sys.exit("refusing: no pause record in runs/minigiant_p2.watchdog.json (the 24-hour clock would be lost)")
print(f"pause record: {s['paused']['trained_s'] / 3600:.2f} h of phase-2 training")
EOF

CKPT=runs/checkpoints/minigiant_p2_selfplay.pth
SHA=$(shasum -a 256 "$CKPT" | cut -d' ' -f1)
PREV_SHA=$(shasum -a 256 "$CKPT.prev" | cut -d' ' -f1)
EPISODE=$(venv/bin/python -c "import torch;print(torch.load('$CKPT',map_location='cpu',weights_only=False)['episodes_completed'])")
TRAINED=$(venv/bin/python runs/tools_scratch/phase2_watchdog.py --trained-now)
UPDATES=$(venv/bin/python runs/tools_scratch/phase2_watchdog.py --updates-now)
S="s3://${BUCKET:-}/state"
# The run's state, by repo-relative path. The pool is synced, never deleted from (nothing in the
# trainer deletes pool files, and an extra or missing file would change what self-play samples).
FILES="$CKPT $CKPT.prev runs/checkpoints/minigiant_p2.pth runs/checkpoints/minigiant_p2_best_r10.pth
runs/checkpoints/minigiant_p2_best_r10.pth.json runs/minigiant_p2.env runs/minigiant_p2.watchdog.json
runs/ab_floor/control_u600.pth runs/HOURLY_STATUS.md runs/WATCHDOG_LOG.md runs/PROGRESS_MINIGIANT_P2.md
runs/PROGRESS_MINIGIANT_P2_R10.md runs/PROGRESS_MINIGIANT_P2_H2H.md
runs/bench/20261123-0546-p2/frozen.pth runs/bench/20261123-1141-p2/frozen.pth"
DIRS="historical_checkpoints runs/pools runs/tools_scratch runs/minigiant_p2_selfplay"

echo "checkpoint episode $EPISODE, sha256 $SHA"
du -shc $DIRS $FILES | tail -1
if [ $DRY = 1 ]; then echo "(dry run: nothing uploaded)"; exit 0; fi

if [ -n "$LOCAL" ]; then
    S="$LOCAL/state"; mkdir -p "$S" "$LOCAL/cloud"
    for f in $FILES; do mkdir -p "$S/$(dirname "$f")"; cp -p "$f" "$S/$f"; done
    for d in $DIRS; do mkdir -p "$S/$d"; rsync -a --exclude "*.partial" --exclude ".tmp_*" --exclude "*.bak_*" "$d/" "$S/$d/"; done
    rsync -a --delete "$HERE/" "$LOCAL/cloud/"
else
    for f in $FILES; do aws s3 cp --only-show-errors "$f" "$S/$f"; done
    for d in $DIRS; do aws s3 sync --only-show-errors "$d" "$S/$d" --exclude "*.partial" --exclude ".tmp_*" --exclude "*.bak_*"; done
    aws s3 sync --only-show-errors "$HERE" "s3://$BUCKET/cloud" --delete
fi
NOW=$(date +%s)
cat > /tmp/clash_manifest.json <<EOF
{"repo": "$REPO", "commit": "$GIT_COMMIT", "checkpoint": "$CKPT", "checkpoint_sha256": "$SHA",
 "prev_sha256": "$PREV_SHA", "episode": $EPISODE, "synced_at": $NOW, "trained_s": $TRAINED, "updates": $UPDATES,
 "holder": "mac", "paused": true}
EOF
if [ -n "$LOCAL" ]; then cp /tmp/clash_manifest.json "$S/MANIFEST.json"
else aws s3 cp --only-show-errors /tmp/clash_manifest.json "$S/MANIFEST.json"; fi
echo "uploaded; MANIFEST.json written ($(date -r $NOW '+%Y-%m-%d %H:%M:%S'))"
echo "Do not resume the run on the Mac while the cloud holds it: two copies would diverge."
