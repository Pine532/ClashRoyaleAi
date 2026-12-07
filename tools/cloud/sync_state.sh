#!/bin/bash
# The run's state to S3, as root:  sync_state.sh periodic|final
# periodic: every 10 min (clash-sync.timer); final: from pause.sh.
#
# - The checkpoint goes up from a staged copy (the trainer replaces the file atomically,
#   so the copy is one whole save) with its sha256 in MANIFEST.json, written LAST: a new
#   instance restores exactly what the manifest names, never a half-synced state.
# - The pool is synced without --delete: nothing in the trainer deletes pool files.
# - Then a heartbeat metric (a CloudWatch alarm fires when it stops for 30 min) and an
#   email for every new benchmark row and every new watchdog note.
set -u
KIND="${1:-periodic}"
. /opt/clash/cloud.conf
. /etc/clash-cloud.env
export AWS_DEFAULT_REGION="$REGION"
exec 8>/run/clash-sync.lock; flock 8
cd "$REPO" || exit 1
S="s3://$BUCKET/state"
IID=$(cat /run/clash-iid 2>/dev/null || { T=$(curl -s --max-time 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60"); curl -s --max-time 2 -H "X-aws-ec2-metadata-token: $T" http://169.254.169.254/latest/meta-data/instance-id | tee /run/clash-iid; })
CK=runs/checkpoints/minigiant_p2_selfplay.pth
STAGE=/var/lib/clash/stage; mkdir -p "$STAGE"
cp -p "$CK" "$STAGE/ckpt.pth"; cp -p "$CK.prev" "$STAGE/ckpt.prev" 2>/dev/null
SHA=$(sha256sum "$STAGE/ckpt.pth" | cut -d' ' -f1); PREV_SHA=$(sha256sum "$STAGE/ckpt.prev" 2>/dev/null | cut -d' ' -f1)
EX=(--exclude "*.partial" --exclude ".tmp_*" --exclude "*.tmp")
q() { aws s3 "$@" --only-show-errors; }
q cp "$STAGE/ckpt.pth" "$S/$CK" && q cp "$STAGE/ckpt.prev" "$S/$CK.prev"
q sync historical_checkpoints "$S/historical_checkpoints" "${EX[@]}"
q sync runs/minigiant_p2_selfplay "$S/runs/minigiant_p2_selfplay" "${EX[@]}"
q sync runs/bench "$S/runs/bench" --exclude "*.pth" "${EX[@]}"
for f in runs/minigiant_p2.watchdog.json runs/HOURLY_STATUS.md runs/WATCHDOG_LOG.md runs/WATCHDOG.out \
         runs/PROGRESS_MINIGIANT_P2.md runs/PROGRESS_MINIGIANT_P2_R10.md runs/PROGRESS_MINIGIANT_P2_H2H.md \
         runs/checkpoints/minigiant_p2_best_r10.pth runs/checkpoints/minigiant_p2_best_r10.pth.json \
         "$(cat runs/minigiant_p2.current_log 2>/dev/null)"; do
    [ -f "$f" ] && q cp "$f" "$S/${f#"$REPO"/}"
done
NOW=$(date +%s)
EPISODE=$(grep -h "Checkpoint saved" "$(cat runs/minigiant_p2.current_log)" 2>/dev/null | tail -1 | grep -o "episode [0-9]*" | grep -o "[0-9]*")
TRAINED=$(sudo -u ubuntu -H venv/bin/python runs/tools_scratch/phase2_watchdog.py --trained-now --at "$NOW" 2>/dev/null || echo null)
UPDATES=$(sudo -u ubuntu -H venv/bin/python runs/tools_scratch/phase2_watchdog.py --updates-now 2>/dev/null || echo null)
PAUSED=$(venv/bin/python -c 'import json;print("true" if json.load(open("runs/minigiant_p2.watchdog.json")).get("paused") else "false")')
cat > "$STAGE/manifest.json" <<EOF
{"repo": "$REPO", "commit": "$(sudo -u ubuntu git rev-parse HEAD)", "checkpoint": "$CK", "checkpoint_sha256": "$SHA",
 "prev_sha256": "$PREV_SHA", "episode": ${EPISODE:-null}, "synced_at": $NOW, "trained_s": $TRAINED, "updates": $UPDATES,
 "holder": "$IID", "paused": $PAUSED, "kind": "$KIND"}
EOF
q cp "$STAGE/manifest.json" "$S/MANIFEST.json"

# The runtime cap's clock: total training-instance time across every machine (the base read at boot,
# plus this machine's uptime, which billing also counts). spot_guard.sh stops the run when it is up.
BASE=$(cat /var/lib/clash/runtime_base 2>/dev/null || echo 0)
RUNTIME=$(( ${BASE%.*} + $(cut -d' ' -f1 /proc/uptime | cut -d. -f1) ))
echo "{\"total_s\": $RUNTIME, \"limit_s\": $(( RUNTIME_LIMIT_HOURS * 3600 )), \"updated\": $NOW, \"instance\": \"$IID\"}" > "$STAGE/runtime.json"
q cp "$STAGE/runtime.json" "$S/RUNTIME.json"

# Heartbeat and progress for the CloudWatch alarm and the phone dashboard.
systemctl is-active -q clash-trainer && ALIVE=1 || ALIVE=0
TH=$(echo "$TRAINED" | awk '{ if ($1 + 0 == $1) printf "%.2f", $1 / 3600; else print 0 }')
aws cloudwatch put-metric-data --namespace Clash --metric-data \
    "MetricName=Heartbeat,Value=1" "MetricName=TrainerRunning,Value=$ALIVE" \
    "MetricName=Episode,Value=${EPISODE:-0}" "MetricName=TrainedHours,Value=$TH" \
    "MetricName=Updates,Value=$( [ "$UPDATES" = null ] && echo 0 || echo "$UPDATES")" \
    "MetricName=RuntimeHours,Value=$(awk "BEGIN{printf \"%.2f\", $RUNTIME/3600}")" 2>/dev/null

# Email what is new since the last sync: benchmark rows and watchdog notes.
SEEN=/var/lib/clash/seen; mkdir -p "$SEEN"; MSG=""
for f in runs/PROGRESS_MINIGIANT_P2.md runs/PROGRESS_MINIGIANT_P2_R10.md runs/PROGRESS_MINIGIANT_P2_H2H.md runs/WATCHDOG_LOG.md; do
    n=$(wc -l < "$f"); key="$SEEN/$(basename "$f")"
    if [ -f "$key" ]; then
        old=$(cat "$key")
        if [ "$n" -gt "$old" ]; then
            new=$(tail -n $(( n - old )) "$f")
            case "$f" in *WATCHDOG_LOG*) new=$(echo "$new" | grep -E "HALT|decision|below|new best|resumed|pause" || true);; esac
            [ -n "$new" ] && MSG="$MSG
== $(basename "$f")
$new"
        fi
    fi
    echo "$n" > "$key"
done
if [ -n "$MSG" ]; then
    aws sns publish --topic-arn "$TOPIC_ARN" --subject "clash: new results" --message "$MSG" >/dev/null || true
fi
