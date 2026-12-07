#!/bin/bash
# The paid GPU benchmark (g6.8xlarge, the user's plan of 2026-12-07), as ubuntu on a bench instance
# (bootstrap.sh bench). Writes nothing the run owns: every part trains or reads a scratch copy of the
# checkpoint, reads the pool through per-file links, and writes under ~/bench.
#
# Part 1 (about 5 min): checks. A short recording of real env outputs (rollout_equivalence.py record),
#   then tools/cloud/cuda_checks.py on it: the same batch and weights through one update at lr 0 on
#   CPU and CUDA (losses, CUDA log-probs against the CPU-sampled ones, skipped minibatches), forward
#   parity, and draws inside the mask: the three ways the Mac's GPU went wrong (TODO L11).
# Part 2 (BENCH_RUN_SECONDS, default 30 min): the Mac's 16 x 250 on CUDA with fix 2 (the code is
#   branch cloud/gpu-fix2), CLOUD_TRAIN_ENV's settings. Updates/h and games/h after a 2-minute
#   warm-up, and the faults: non-finite skips, non-finite sampled log-probs, NaN losses, Tracebacks.
# Part 3 (about 12 min): the per-build seed check. Seeded deals differ between the Mac's libc++ and
#   Linux's libstdc++ (UPSTREAM item 36), so cloud benchmark rows are a fresh sample; copies with
#   known Mac scores are re-measured.
# Part 4 (about 3 min, the user's addition 2026-12-06): runs/tools_scratch/profile_update.py on CUDA.
# Verdict (the user's go/no-go, 2026-12-07): GO only with at least 250 updates/h AND zero faults
# (the run's counters, the checks' findings). Result: runs/CLOUD_BENCH.md, uploaded and emailed.
set -u
. /opt/clash/cloud.conf
. /etc/clash-cloud.env                    # instance values win over the defaults
export AWS_DEFAULT_REGION="$REGION"
RUN_SECONDS="${BENCH_RUN_SECONDS:-1800}"
DEVICE="${BENCH_DEVICE:-cuda}"           # the container test runs the mechanics on cpu
SEED_CHECK="${BENCH_SEED_CHECK:-1}"      # the container test skips it (4 x 200 games under emulation)
WARMUP_SECONDS=120                       # startup and the first update are not counted
FLOOR=250
B="$HOME/bench"; mkdir -p "$B"; cd "$REPO" || exit 1
OUT="$REPO/runs/CLOUD_BENCH.md"
CK="$REPO/runs/checkpoints/minigiant_p2_selfplay.pth"
ENVF="$REPO/runs/minigiant_p2.env"; DECKS="$REPO/runs/pools/minigiant/batch_4.json"
SHIM='import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execv(sys.argv[1], sys.argv[1:])'
TOKEN=$(curl -s --max-time 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 600")
md() { curl -s --max-time 2 -H "X-aws-ec2-metadata-token: $TOKEN" "http://169.254.169.254/latest/meta-data/$1"; }
ITYPE=$(md instance-type); AZ=$(md placement/availability-zone)
PRICE=$(aws ec2 describe-spot-price-history --instance-types "$ITYPE" --availability-zone "$AZ" \
        --product-descriptions "Linux/UNIX" --max-items 1 --query 'SpotPriceHistory[0].SpotPrice' --output text 2>/dev/null)
for kv in $CLOUD_TRAIN_ENV; do export "$kv"; done
export CLASH_DEVICE="$DEVICE"
mkdir -p "$B/pool"; for f in "$REPO"/historical_checkpoints/*.pth; do ln -sf "$f" "$B/pool/"; done

# Part 1: the checks.
EQ="venv/bin/python -u python_ai/tools/rollout_equivalence.py"
$EQ record --repo "$REPO" --checkpoint "$CK" --pool "$B/pool" --env-file "$ENVF" --deck-pool "$DECKS" \
    --out "$B/rec.pkl" --device cpu --iters 2 --envs 4 --steps 50 > "$B/record.log" 2>&1
if [ "$DEVICE" = cuda ]; then
    venv/bin/python -u /opt/clash/cuda_checks.py --repo "$REPO" --checkpoint "$CK" --pool "$B/pool" --env-file "$ENVF" \
        --deck-pool "$DECKS" --recording "$B/rec.pkl" --out "$B/cuda_checks.json" > "$B/cuda_checks.txt" 2>&1
    CHECKS="$(grep '^CUDA CHECKS:' "$B/cuda_checks.txt" || echo 'CUDA CHECKS: did not finish (see results/bench/cuda_checks.txt)')"
else
    CHECKS="CUDA CHECKS: skipped (BENCH_DEVICE=$DEVICE)"
fi

# Part 2: throughput and faults, on a scratch copy.
D="$B/run"; mkdir -p "$D/ckpt" "$D/art/historical_checkpoints"
cp "$CK" "$D/ckpt/minigiant_p2_selfplay.pth"
for f in "$B"/pool/*.pth; do ln -sf "$(readlink -f "$f")" "$D/art/historical_checkpoints/"; done
(
    set -a; . "$ENVF"; set +a
    export CLASH_DECK_POOL="$DECKS" CLASH_WEIGHTS="$D/ckpt/minigiant_p2.pth" CLASH_LOGDIR="$D/tb" \
           CLASH_ARTIFACT_DIR="$D/art" PYTHONDONTWRITEBYTECODE=1
    exec venv/bin/python -c "$SHIM" venv/bin/python -u python_ai/trainers/train_selfplay.py > "$D/out.log" 2>&1
) &
PID=$!; T0=$(date +%s); : > "$D/samples.csv"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 20 > "$D/gpu.txt" 2>/dev/null & NV=$!
mpstat 20 > "$D/cpu.txt" & MP=$!
while [ $(( $(date +%s) - T0 )) -lt "$RUN_SECONDS" ] && kill -0 $PID 2>/dev/null; do
    sleep 20
    ep=$(grep -h "^Episodes: " "$D/out.log" | tail -1 | awk '{print $2}')
    echo "$(( $(date +%s) - T0 )),$(grep -c 'Update @' "$D/out.log"),${ep:-0}" >> "$D/samples.csv"
done
ALIVE_AT_END=0; kill -0 $PID 2>/dev/null && ALIVE_AT_END=1
kill -INT $PID 2>/dev/null; wait $PID; kill $NV $MP 2>/dev/null

# Part 3: the seed check (scratch rows; the run's PROGRESS files are not touched).
R="$B/rebaseline"; mkdir -p "$R"; DECK=$(grep ^CLASH_DECK= "$ENVF" | cut -d= -f2)
START="$REPO/runs/ab_floor/control_u600.pth"; LATE="$REPO/runs/bench/20261123-1141-p2/frozen.pth"
if [ "$SEED_CHECK" = 1 ]; then
nice -n 19 venv/bin/python -u runs/tools_scratch/bench.py "$REPO" "$START" "$DECK" 200 "$R/start_r10" "$R/rows.md" --rung 10 > "$R/start_r10.json" 2> "$R/start_r10.err"
nice -n 19 venv/bin/python -u runs/tools_scratch/bench.py "$REPO" "$START" "$DECK" 200 "$R/start_r3" "$R/rows.md" > "$R/start_r3.json" 2> "$R/start_r3.err"
nice -n 19 venv/bin/python -u runs/tools_scratch/bench.py "$REPO" "$LATE" "$DECK" 200 "$R/late_r10" "$R/rows.md" --rung 10 > "$R/late_r10.json" 2> "$R/late_r10.err"
nice -n 19 venv/bin/python -u runs/tools_scratch/h2h.py "$REPO" "$START" "$START" "$DECK" 200 "$R/null_h2h" "$R/h2h.md" > "$R/null_h2h.json" 2> "$R/null_h2h.err"
fi

# Part 4: where one iteration's time goes here.
timeout 900 venv/bin/python -u runs/tools_scratch/profile_update.py "$B/profile" "$DEVICE" --iters 2 --ops \
    --checkpoint "$CK" --pool "$B/pool" > "$B/profile.txt" 2>&1 || echo "(the profiler failed or timed out)" >> "$B/profile.txt"

venv/bin/python - "$B" "$OUT" "${ITYPE:-?}" "${AZ:-?}" "${PRICE:-unknown}" "$WARMUP_SECONDS" "$FLOOR" "$CHECKS" "$ALIVE_AT_END" "$RUN_SECONDS" "$SEED_CHECK" <<'EOF'
import json, os, re, sys
B, out, itype, az, price, warm, floor, checks, alive, run_s, seed_check = sys.argv[1:12]
warm, floor, alive, run_s = int(warm), int(floor), alive == "1", int(run_s)
price_f = float(price) if re.fullmatch(r"[0-9.]+", price or "") else None
log = open(os.path.join(B, "run", "out.log"), errors="replace").read()
rows = [tuple(map(int, l.split(","))) for l in open(os.path.join(B, "run", "samples.csv")) if l.strip()]
rows = [r for r in rows if r[0] >= warm and r[1] >= 1]
uph = gph = None
if len(rows) >= 2 and rows[-1][1] > rows[0][1]:
    (t0, u0, e0), (t1, u1, e1) = rows[0], rows[-1]
    uph, gph = (u1 - u0) * 3600 / (t1 - t0), (e1 - e0) * 3600 / (t1 - t0)
updates = log.count(">> Update @")
faults = {
    "non-finite minibatch skips": log.count("non-finite minibatch"),
    "non-finite sampled log-probs": log.count("non-finite log-prob for a sampled action"),
    "NaN or inf in an update line": sum(1 for l in log.splitlines() if "Update @" in l and re.search(r"\b(nan|inf)\b", l)),
    "Tracebacks before the stop": log.split(">>> Interrupted")[0].count("Traceback"),
    "trainer gone before the end": 0 if alive else 1,
}
checks_ok = checks.startswith("CUDA CHECKS: PASS")
fault_total = sum(faults.values()) + (0 if checks_ok or "skipped" in checks else 1)
go = uph is not None and uph >= floor and fault_total == 0
def avg(path, col):
    vals = []
    for l in open(path, errors="replace"):
        parts = [p.strip().rstrip(" %MiB") for p in l.split(",")] if "," in l else l.split()
        try:
            vals.append(float(parts[col]))
        except (ValueError, IndexError):
            pass
    return sum(vals) / len(vals) if vals else None
gpu_util = avg(os.path.join(B, "run", "gpu.txt"), 0) if os.path.exists(os.path.join(B, "run", "gpu.txt")) else None
idle = avg(os.path.join(B, "run", "cpu.txt"), -1)
L = [f"# Cloud benchmark: {itype} ({az}), spot ${price}/h at the start", "",
     f"**Verdict: {'GO' if go else 'NO-GO'}** (the user's rule: at least {floor} updates/h and zero faults).", "",
     "Mac reference (16 x 250): MPS 446 updates/h over phase 2's 16.8 h; with fix 2, MPS measured about +15% "
     "in interleaved A/Bs (TODO 26).", "",
     f"| Measure | Value |", "|---|---|",
     f"| Updates/h (16 x 250, fix 2, after a {warm // 60}-min warm-up) | {uph:.0f} |" if uph else "| Updates/h | no measurable update |",
     f"| Games/h | {gph:,.0f} |" if gph else "| Games/h | - |",
     f"| Updates in the {run_s // 60}-min run | {updates} |",
     f"| GPU busy (nvidia-smi, mean) | {gpu_util:.0f}% |" if gpu_util is not None else "| GPU busy | - |",
     f"| CPU busy (mpstat, mean) | {100 - idle:.0f}% |" if idle is not None else "| CPU busy | - |"]
if price_f and uph:
    L.append(f"| $ per 1,000 updates at ${price_f}/h | {price_f * 1000 / uph:.2f} |")
    L.append(f"| Updates in 10 days at this pace | {uph * 240:,.0f} |")
L += ["", "## Faults (all must be 0)", "", "| Fault | Count |", "|---|---|"]
L += [f"| {k} | {v} |" for k, v in faults.items()]
L += [f"| CUDA checks | {checks} |", ""]
L += ["## Seed check (Mac scores from runs/PROGRESS_MINIGIANT_P2*.md and runs/ab_floor)", "",
      "| Copy | Benchmark | Mac | Cloud |", "|---|---|---|---|"]
def res(name):
    try:
        lines = [l for l in open(os.path.join(B, "rebaseline", name)).read().splitlines() if l.startswith("{")]
        return json.loads(lines[-1])
    except Exception as exc:
        return {"error": repr(exc)}
for name, label, mac in (("start_r10.json", "start copy, rung 10", "144/200"), ("start_r3.json", "start copy, rung 3", "181/200"),
                         ("late_r10.json", "Mon 11:41 copy, rung 10", "116/200"), ("null_h2h.json", "start vs itself, head-to-head", "0.535")):
    r = res(name)
    cloud = ("skipped" if seed_check != "1" else
             (f"{r['score']:.3f}" if "h2h" in name else f"{r.get('wins')}/{r.get('n')}") if "error" not in r else r["error"])
    L.append(f"| {label.split(',')[0]} | {label.split(', ')[1]} | {mac} | {cloud} |")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
EOF
{
    echo; echo "## CUDA checks (tools/cloud/cuda_checks.py)"; echo; echo '```'
    if [ -f "$B/cuda_checks.txt" ]; then
        sed -n '/"update_at_lr0"/,/"sampling"/p' "$B/cuda_checks.txt" | head -60; tail -1 "$B/cuda_checks.txt"
    else
        echo "$CHECKS"
    fi
    echo '```'
    echo; echo "## Where one iteration's time goes on this machine ($DEVICE, 16 x 250)"; echo; echo '```'
    sed -n '/^== .*, torch threads/,/^updates\/h at this pace/p' "$B/profile.txt"; grep "profiler failed" "$B/profile.txt"
    sed -n '/top operators/,/Self CPU time total/p' "$B/profile.txt" | head -16
    echo '```'
} >> "$OUT"
aws s3 cp --only-show-errors "$OUT" "s3://$BUCKET/results/CLOUD_BENCH.md"
aws s3 sync --only-show-errors "$B" "s3://$BUCKET/results/bench" --exclude "*.pth" --exclude "*/art/*" --exclude "*/tb/*" --exclude "pool/*" --exclude "*.pkl"
aws sns publish --topic-arn "$TOPIC_ARN" --subject "clash: GPU benchmark $(grep -o 'Verdict: [A-Z-]*' "$OUT" | head -1)" --message "$(cat "$OUT")" >/dev/null
