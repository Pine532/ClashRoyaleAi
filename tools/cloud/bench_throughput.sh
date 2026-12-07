#!/bin/bash
# The 1-hour benchmark, as ubuntu on a bench instance (bootstrap.sh bench). Writes nothing
# the run owns: every arm trains a scratch copy of the checkpoint, reads the pool through
# per-file links, and writes its snapshots, TensorBoard and log under ~/bench.
#
# Part 1 (about 45 min): the real phase-2 trainer, CPU only.
#   a. Thread sweep on the Mac's 16 x 250 (3 x 5 min): OMP_NUM_THREADS sets torch's threads in the
#      learner and every worker. The container test (2026-12-06, 18 cores) measured 42 updates/h at
#      the default (one thread per core) against 154 at 4 threads: the learner's small matrices
#      lose more to thread overhead than they gain. It changes how the work is split, not what is
#      computed.
#   b. The other shapes at the sweep's best thread count (3 x 10 min). Rows per update = envs x
#      steps; 40 x 100 and 80 x 50 keep the Mac's 4,000 (python_ai/rl/config.py: "with more envs,
#      a shorter rollout keeps the update's size"), 64 x 250 is 4x bigger.
# Part 2 (about 12 min): the per-build seed check. Seeded deals differ between the Mac's
#   libc++ and Linux's libstdc++ (UPSTREAM item 36), so cloud benchmark rows are a fresh
#   sample, not the Mac's games replayed. Copies with known Mac scores are re-measured here.
# Part 3 (about 3 min, the user's addition 2026-12-06): runs/tools_scratch/profile_update.py on this CPU at
#   the sweep's best thread count, so a miss against the 250 updates/h floor comes with where the time went.
# Result: runs/CLOUD_BENCH.md, uploaded to S3 and emailed.
set -u
. /etc/clash-cloud.env
export AWS_DEFAULT_REGION="$REGION"
SWEEP_THREADS="${BENCH_SWEEP_THREADS:-2 4 8}"
SWEEP_SECONDS="${BENCH_SWEEP_SECONDS:-360}"
SHAPES="${BENCH_SHAPES:-40x100 80x50 64x250}"
ARM_SECONDS="${BENCH_ARM_SECONDS:-540}"
WARMUP_SECONDS=120                       # startup and the first update are not counted
B="$HOME/bench"; mkdir -p "$B"; cd "$REPO" || exit 1
OUT="$REPO/runs/CLOUD_BENCH.md"
CK="$REPO/runs/checkpoints/minigiant_p2_selfplay.pth"
SHIM='import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execv(sys.argv[1], sys.argv[1:])'
TOKEN=$(curl -s --max-time 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 600")
md() { curl -s --max-time 2 -H "X-aws-ec2-metadata-token: $TOKEN" "http://169.254.169.254/latest/meta-data/$1"; }
ITYPE=$(md instance-type); AZ=$(md placement/availability-zone)
PRICE=$(aws ec2 describe-spot-price-history --instance-types "$ITYPE" --availability-zone "$AZ" \
        --product-descriptions "Linux/UNIX" --max-items 1 --query 'SpotPriceHistory[0].SpotPrice' --output text 2>/dev/null)

# run_arm LABEL ENVS STEPS THREADS SECONDS: one scratch training run, sampled every 20 s.
run_arm() {
    local label=$1 envs=$2 steps=$3 threads=$4 secs=$5 D="$B/$1"
    mkdir -p "$D/ckpt" "$D/art/historical_checkpoints"
    cp "$CK" "$D/ckpt/minigiant_p2_selfplay.pth"
    for f in "$REPO"/historical_checkpoints/*.pth; do ln -sf "$f" "$D/art/historical_checkpoints/"; done
    (
        set -a; . runs/minigiant_p2.env; set +a
        export CLASH_DECK_POOL="$REPO/runs/pools/minigiant/batch_4.json" CLASH_DEVICE=cpu OMP_NUM_THREADS=$threads \
               CLASH_NUM_ENVS=$envs CLASH_UPDATE_TIMESTEP=$steps CLASH_WEIGHTS="$D/ckpt/minigiant_p2.pth" \
               CLASH_LOGDIR="$D/tb" CLASH_ARTIFACT_DIR="$D/art" PYTHONDONTWRITEBYTECODE=1
        exec venv/bin/python -c "$SHIM" venv/bin/python -u python_ai/trainers/train_selfplay.py > "$D/out.log" 2> "$D/err.log"
    ) &
    local PID=$! T0; T0=$(date +%s); mpstat 20 > "$D/cpu.txt" & local MP=$!
    echo "$label $envs $steps $threads" > "$D/arm.txt"; : > "$D/samples.csv"
    while [ $(( $(date +%s) - T0 )) -lt "$secs" ]; do
        sleep 20
        local ep; ep=$(grep -h "^Episodes: " "$D/out.log" | tail -1 | awk '{print $2}')
        echo "$(( $(date +%s) - T0 )),$(grep -c 'Update @' "$D/out.log"),${ep:-0}" >> "$D/samples.csv"
    done
    kill -INT $PID; wait $PID; kill $MP
    echo "$label" >> "$B/arms.txt"
}
# updates/h of an arm after its warm-up (the same rule as the summary below).
rate() { python3 -c "
import sys; r=[tuple(map(int,l.split(','))) for l in open('$B/$1/samples.csv') if l.strip()]
r=[x for x in r if x[0]>=$WARMUP_SECONDS and x[1]>=1]
print(0 if len(r)<2 else (r[-1][1]-r[0][1])*3600/(r[-1][0]-r[0][0]))"; }

: > "$B/arms.txt"
BEST_T=""; BEST_R=0
for t in $SWEEP_THREADS; do
    run_arm "16x250-t$t" 16 250 "$t" "$SWEEP_SECONDS"
    r=$(rate "16x250-t$t"); if python3 -c "import sys; sys.exit(0 if $r > $BEST_R else 1)"; then BEST_R=$r; BEST_T=$t; fi
done
BEST_T=${BEST_T:-4}
for shape in $SHAPES; do run_arm "$shape-t$BEST_T" "${shape%x*}" "${shape#*x}" "$BEST_T" "$ARM_SECONDS"; done

# Part 2: the seed check (scratch rows; the run's PROGRESS files are not touched).
R="$B/rebaseline"; mkdir -p "$R"; DECK=$(grep ^CLASH_DECK= runs/minigiant_p2.env | cut -d= -f2)
export OMP_NUM_THREADS=$BEST_T
START="$REPO/runs/ab_floor/control_u600.pth"; LATE="$REPO/runs/bench/20261123-1141-p2/frozen.pth"
nice -n 19 venv/bin/python -u runs/tools_scratch/bench.py "$REPO" "$START" "$DECK" 200 "$R/start_r10" "$R/rows.md" --rung 10 > "$R/start_r10.json" 2> "$R/start_r10.err"
nice -n 19 venv/bin/python -u runs/tools_scratch/bench.py "$REPO" "$START" "$DECK" 200 "$R/start_r3" "$R/rows.md" > "$R/start_r3.json" 2> "$R/start_r3.err"
nice -n 19 venv/bin/python -u runs/tools_scratch/bench.py "$REPO" "$LATE" "$DECK" 200 "$R/late_r10" "$R/rows.md" --rung 10 > "$R/late_r10.json" 2> "$R/late_r10.err"
nice -n 19 venv/bin/python -u runs/tools_scratch/h2h.py "$REPO" "$START" "$START" "$DECK" 200 "$R/null_h2h" "$R/h2h.md" > "$R/null_h2h.json" 2> "$R/null_h2h.err"

# Part 3: where one iteration's time goes here (scratch copy; the harness asserts it never touches the run).
timeout 900 venv/bin/python -u runs/tools_scratch/profile_update.py "$B/profile" cpu --threads "$BEST_T" --iters 2 --ops \
    > "$B/profile.txt" 2>&1 || echo "(the profiler failed or timed out; full output in results/bench/profile.txt)" >> "$B/profile.txt"

venv/bin/python - "$B" "$OUT" "$ITYPE" "$AZ" "${PRICE:-unknown}" "$(tr '\n' ' ' < "$B/arms.txt")" "$WARMUP_SECONDS" <<'EOF'
import json, os, sys
B, out, itype, az, price, arms, warm = sys.argv[1:8]; warm = int(warm)
price_f = float(price) if price not in ("unknown", "None", "") else None
L = [f"# Cloud benchmark: {itype} ({az}), spot ${price}/h at the start", "",
     "Mac reference (16 x 250): MPS 446 updates/h and 13,467 games/h (phase 2, 16.8 h, 2026-11-22/23); "
     "CPU only about 180 updates/h and 5,500 games/h (7-minute probe, 2026-12-06).", "",
     "The user's rules (DECISIONS 2026-12-06): keep 16 x 250 unless 40 x 100 or 80 x 50 is at least 25% faster; "
     "no 64 x 250 before the 24-hour decision; no long run if the best is under 250 updates/h.", "",
     "| Envs x steps | Threads | Rows/update | Updates/h | Games/h | Games/update | CPU busy | $ per 1,000 updates | $ per 100k games |",
     "|---|---|---|---|---|---|---|---|---|"]
for arm in arms.split():
    rows = [tuple(map(int, l.split(","))) for l in open(os.path.join(B, arm, "samples.csv")) if l.strip()]
    rows = [r for r in rows if r[0] >= warm and r[1] >= 1]
    if len(rows) < 2 or rows[-1][1] == rows[0][1]:
        L.append(f"| {arm} | | | no measurable update after the warm-up | | | | | |"); continue
    (t0, u0, e0), (t1, u1, e1) = rows[0], rows[-1]
    uph, gph = (u1 - u0) * 3600 / (t1 - t0), (e1 - e0) * 3600 / (t1 - t0)
    idle = [float(l.split()[-1]) for l in open(os.path.join(B, arm, "cpu.txt")) if l.strip() and l.split()[-1].replace(".", "").isdigit()]
    busy = f"{100 - sum(idle) / len(idle):.0f}%" if idle else "?"
    _, e, s, th = open(os.path.join(B, arm, "arm.txt")).read().split()
    c1k = f"{price_f * 1000 / uph:.2f}" if price_f else "?"
    c100k = f"{price_f * 100000 / gph:.2f}" if price_f and gph else "?"
    L.append(f"| {e} x {s} | {th} | {int(e) * int(s):,} | {uph:.0f} | {gph:,.0f} | {(e1 - e0) / max(1, u1 - u0):.1f} | {busy} | {c1k} | {c100k} |")
L += ["", "## Seed check (Mac scores from runs/PROGRESS_MINIGIANT_P2*.md and runs/ab_floor)", "",
      "| Copy | Benchmark | Mac | Cloud |", "|---|---|---|---|"]
def res(name):
    try:
        # The result is the last stdout line that is a JSON object (progress lines come before it).
        lines = [l for l in open(os.path.join(B, "rebaseline", name)).read().splitlines() if l.startswith("{")]
        return json.loads(lines[-1])
    except Exception as exc:
        return {"error": repr(exc)}
for name, label, mac in (("start_r10.json", "start copy, rung 10", "144/200"), ("start_r3.json", "start copy, rung 3", "181/200"),
                         ("late_r10.json", "Mon 11:41 copy, rung 10", "116/200"), ("null_h2h.json", "start vs itself, head-to-head", "0.535")):
    r = res(name)
    cloud = (f"{r['score']:.3f}" if "score" in r and "h2h" in name else f"{r.get('wins')}/{r.get('n')}") if "error" not in r else r["error"]
    L.append(f"| {label.split(',')[0]} | {label.split(', ')[1]} | {mac} | {cloud} |")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
EOF
{
    echo; echo "## Where one iteration's time goes on this machine (CPU, $BEST_T threads, 16 x 250)"; echo
    echo '```'
    sed -n '/^== cpu, torch threads/,/^updates\/h at this pace/p' "$B/profile.txt"
    grep "profiler failed" "$B/profile.txt"
    sed -n '/top operators/,/Self CPU time total/p' "$B/profile.txt" | head -16
    echo '```'
} >> "$OUT"
aws s3 cp --only-show-errors "$OUT" "s3://$BUCKET/results/CLOUD_BENCH.md"
aws s3 sync --only-show-errors "$B" "s3://$BUCKET/results/bench" --exclude "*.pth" --exclude "*/art/*" --exclude "*/tb/*"
aws sns publish --topic-arn "$TOPIC_ARN" --subject "clash: cloud benchmark done" --message "$(cat "$OUT")" >/dev/null
