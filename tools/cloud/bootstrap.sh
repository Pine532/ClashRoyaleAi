#!/bin/bash
# On the instance, as root, from the launch user data:  bootstrap.sh train|bench
#
# 1. Packages, Python 3.11 (uv), the AWS CLI; the clock on the Mac's time zone
#    (the watchdog's 6-hour grid is local time).
# 2. Clone the fork at GIT_COMMIT into the Mac's repo path (from MANIFEST.json),
#    build the engine and its Python bindings, install python_ai's requirements.
# 3. The test suites: C++ (exactly the one expected failure, exit 0) and Python
#    (only ALLOWED_PY_FAILURES may fail). Anything else stops here.
# 4. Restore the run's state from S3 and check the checkpoint's sha256 (falls
#    back to .prev if needed).
# 5. bench: tools/cloud/bench_throughput.sh, then the instance shuts down
#    (terminate-on-shutdown). train: the trainer, then the watchdog --resume,
#    the spot guard, the shutdown hook and the 10-minute sync to S3.
#
# Every failure path sends an alert and, in train mode, sets the Auto Scaling
# group to 0 before shutting down: a failing boot must not relaunch forever.
set -uo pipefail
MODE="${1:?train or bench}"
. /opt/clash/cloud.conf
. /etc/clash-cloud.env                    # BUCKET, REGION, TOPIC_ARN, ASG, EXPECT_GPU (the user data); wins over the defaults
EXPECT_GPU="${EXPECT_GPU:-1}"             # 0 only in the container test, which has no GPU
export AWS_DEFAULT_REGION="$REGION"
LOGF=/var/log/clash-bootstrap.log
exec > >(tee -a "$LOGF") 2>&1
step() { echo "=== $(date '+%F %T') $*"; }
IID=$(curl -s --max-time 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60" \
      | xargs -I{} curl -s --max-time 2 -H "X-aws-ec2-metadata-token: {}" http://169.254.169.254/latest/meta-data/instance-id)
IID="${IID:-no-metadata-$(hostname)}"     # a container test has no instance metadata
echo "$IID" > /run/clash-iid
notify() { aws sns publish --topic-arn "$TOPIC_ARN" --subject "clash $MODE: $1" --message "$2 (instance $IID)" >/dev/null || true; }
fail() {
    step "FAILED: $1"
    aws s3 cp --only-show-errors "$LOGF" "s3://$BUCKET/logs/bootstrap-$IID.log" || true
    notify "boot failed" "$1. Log: s3://$BUCKET/logs/bootstrap-$IID.log. The run is NOT running."
    if [ "$MODE" = train ]; then
        # A trainer that started is paused properly (save, clock, sync) before the machine goes.
        systemctl is-active -q clash-trainer 2>/dev/null && /opt/clash/pause.sh "boot failed: $1"
        aws autoscaling set-desired-capacity --auto-scaling-group-name "$ASG" --desired-capacity 0 || true
    fi
    shutdown -h +1; exit 1
}

step "1. packages"
# A benchmark instance ends itself whatever happens: setup (about 35 min) + about 55 min + margin.
[ "$MODE" = bench ] && shutdown -h +180
export DEBIAN_FRONTEND=noninteractive
apt-get update -q && apt-get install -yq build-essential cmake ninja-build git jq unzip curl sysstat tzdata rsync \
    || fail "apt-get"
timedatectl set-timezone America/New_York 2>/dev/null || ln -sf /usr/share/zoneinfo/America/New_York /etc/localtime
[ "$(date +%Z)" = EST ] || [ "$(date +%Z)" = EDT ] || fail "time zone not set (the watchdog's grid is local time)"
if ! command -v aws >/dev/null; then
    curl -sSL "https://awscli.amazonaws.com/awscli-exe-linux-$(uname -m).zip" -o /tmp/awscli.zip && unzip -q /tmp/awscli.zip -d /tmp \
        && /tmp/aws/install || fail "AWS CLI install"
fi

step "2. manifest, clone, build"
aws s3 cp --only-show-errors "s3://$BUCKET/state/MANIFEST.json" /tmp/manifest.json || fail "no MANIFEST.json in S3"
REPO=$(jq -r .repo /tmp/manifest.json)
HOLDER=$(jq -r .holder /tmp/manifest.json)
# One writer at a time: a holder that is another instance still running means two runs would diverge.
if [ "$MODE" = train ] && [ "$HOLDER" != mac ] && [ "$HOLDER" != "$IID" ]; then
    STATE=$(aws ec2 describe-instances --instance-ids "$HOLDER" --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null)
    case "$STATE" in pending|running|stopping) fail "the state is held by $HOLDER, which is still $STATE";; esac
fi
U=ubuntu
mkdir -p "$(dirname "$REPO")" && chown "$U:$U" "$(dirname "$REPO")"
as_u() { sudo -u "$U" -H bash -lc "export AWS_DEFAULT_REGION=$REGION; cd '$REPO' 2>/dev/null; $*"; }
if [ ! -d "$REPO/.git" ]; then
    sudo -u "$U" git clone -q "$GIT_URL" "$REPO" || fail "git clone"
fi
as_u "git fetch -q origin && git checkout -q $GIT_COMMIT" || fail "git checkout $GIT_COMMIT"
as_u "curl -LsSf https://astral.sh/uv/install.sh | sh" >/dev/null || fail "uv install"
as_u "~/.local/bin/uv python install 3.11 && ~/.local/bin/uv venv --seed --python 3.11 venv" || fail "Python 3.11 venv"
# Worker processes start with "spawn", as on the Mac: Linux's "fork" deadlocks the trainer's
# workers in their first torch call (clash_spawn_default.py has the evidence).
SITE=$(as_u "venv/bin/python -c 'import site; print(site.getsitepackages()[0])'" | tail -1)
install -o "$U" -g "$U" -m 644 /opt/clash/clash_spawn_default.py "$SITE/" \
    && echo "import clash_spawn_default" > "$SITE/clash_spawn_default.pth" && chown "$U:$U" "$SITE/clash_spawn_default.pth" \
    || fail "spawn default"
[ "$(as_u "venv/bin/python -c 'import multiprocessing as m; print(m.get_start_method())'" | tail -1)" = spawn ] || fail "spawn default not in effect"
as_u "venv/bin/pip install -q . && venv/bin/pip install -q -r python_ai/requirements.txt pytest==9.2.0" || fail "pip install (engine or requirements)"
as_u "venv/bin/python tools/audit/verify_pyd.py" || fail "verify_pyd.py"

# The GPU: the image's NVIDIA driver, and torch able to use it. PyPI's x86_64 torch is a CUDA build;
# if its CUDA runtime is newer than the driver supports, the same torch version from an older CUDA
# index is tried (cu128, then cu126) before giving up.
if [ "$EXPECT_GPU" = 1 ]; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || fail "no NVIDIA driver (nvidia-smi)"
    cuda_ok() { as_u "venv/bin/python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)'"; }
    if ! cuda_ok; then
        TV=$(grep -E '^torch==' "$REPO/python_ai/requirements.txt" | cut -d= -f3)
        for idx in cu128 cu126; do
            step "torch $TV cannot reach the GPU; trying the $idx build"
            as_u "venv/bin/pip install -q --force-reinstall torch==$TV --index-url https://download.pytorch.org/whl/$idx \
                  && venv/bin/pip install -q -r python_ai/requirements.txt" && cuda_ok && break
        done
        cuda_ok || fail "torch cannot use the GPU (see the driver above and the CUDA build of torch)"
    fi
    as_u "venv/bin/python -c 'import torch; print(\"torch\", torch.__version__, \"CUDA\", torch.version.cuda, torch.cuda.get_device_name(0))'"
fi

step "3. tests"
# The venv's Python 3.11 for pybind11, as the README's activated venv gives on the Mac: Ubuntu's own
# python3 is 3.12 without headers, and CMake picks it otherwise (the container test, 2026-12-06).
as_u ". venv/bin/activate && cmake -S . -B build_test -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$REPO/venv/bin/python \
      -DPYTHON_EXECUTABLE=$REPO/venv/bin/python >/dev/null && cmake --build build_test --target ClashRoyaleTests" \
    || fail "C++ test build"
as_u "./build_test/ClashRoyaleTests > /tmp/cpp_tests.txt 2>&1"; CPP_RC=$?
tail -3 /tmp/cpp_tests.txt
# The invariant (CLAUDE.md): exit 0 and exactly one case failing as expected (test_navigation_wedge).
[ "$CPP_RC" = 0 ] && grep -q "| 1 failed as expected" /tmp/cpp_tests.txt \
    || fail "C++ suite: exit $CPP_RC; $(grep 'test cases:' /tmp/cpp_tests.txt | tail -1)"
as_u "venv/bin/python -m pytest python_ai/tests -q -p no:cacheprovider -rf > /tmp/py_tests.txt 2>&1"
allowed() { local a; for a in $ALLOWED_PY_FAILURES; do [[ "$1" == "$a"* ]] && return 0; done; return 1; }
UNEXPECTED=""
for t in $(grep '^FAILED ' /tmp/py_tests.txt | awk '{print $2}'); do allowed "$t" || UNEXPECTED="$UNEXPECTED $t"; done
grep -q " passed" /tmp/py_tests.txt || UNEXPECTED="$UNEXPECTED (the suite did not run: $(tail -1 /tmp/py_tests.txt))"
tail -1 /tmp/py_tests.txt
[ -z "$UNEXPECTED" ] || fail "unexpected Python test failures: $UNEXPECTED"

step "4. restore the run's state"
as_u "aws s3 sync --only-show-errors s3://$BUCKET/state/ '$REPO/' --exclude MANIFEST.json" || fail "state download"
CK="$REPO/$(jq -r .checkpoint /tmp/manifest.json)"
SHA=$(sha256sum "$CK" | cut -d' ' -f1)
if [ "$SHA" != "$(jq -r .checkpoint_sha256 /tmp/manifest.json)" ]; then
    # The checkpoint changed after the manifest was written (a save during the last sync): .prev must match then.
    [ "$(sha256sum "$CK.prev" | cut -d' ' -f1)" = "$(jq -r .prev_sha256 /tmp/manifest.json)" ] || fail "checkpoint sha256 mismatch"
fi
as_u "venv/bin/python -c \"import torch;c=torch.load('$CK',map_location='cpu',weights_only=False);print('checkpoint episode',c['episodes_completed'],'optimizer entries',len(c['optimizer']['state']))\"" \
    || fail "checkpoint does not load"
chmod +x /opt/clash/*.sh                  # the scripts came from s3://$BUCKET/cloud (user data), not the repo
echo "REPO=$REPO" >> /etc/clash-cloud.env
aws s3 cp --only-show-errors /tmp/cpp_tests.txt "s3://$BUCKET/logs/tests-cpp-$IID.txt"
aws s3 cp --only-show-errors /tmp/py_tests.txt "s3://$BUCKET/logs/tests-py-$IID.txt"

if [ "$MODE" = bench ]; then
    step "5. benchmark"
    notify "setup passed" "Build and tests passed; the 1-hour benchmark starts now."
    sudo -u "$U" -H /opt/clash/bench_throughput.sh || notify "benchmark error" "see s3://$BUCKET/logs/"
    aws s3 cp --only-show-errors "$LOGF" "s3://$BUCKET/logs/bootstrap-$IID.log"
    shutdown -h now; exit 0
fi

step "5. train"
# The runtime cap (the user, 2026-12-07): total training-instance time across every machine, kept in
# s3://BUCKET/state/RUNTIME.json by sync_state.sh and enforced by spot_guard.sh. A boot past it stops here.
mkdir -p /var/lib/clash
aws s3 cp --only-show-errors "s3://$BUCKET/state/RUNTIME.json" /tmp/runtime.json 2>/dev/null || echo '{"total_s": 0}' > /tmp/runtime.json
USED=$(jq -r '.total_s // 0' /tmp/runtime.json); LIMIT=$(( RUNTIME_LIMIT_HOURS * 3600 ))
echo "$USED" > /var/lib/clash/runtime_base
[ "${USED%.*}" -lt "$LIMIT" ] || fail "the runtime cap is used up ($(( ${USED%.*} / 3600 )) h of $RUNTIME_LIMIT_HOURS h)"
W="$REPO/runs/tools_scratch/phase2_watchdog.py"
if as_u "venv/bin/python -c \"import json,sys;sys.exit(0 if json.load(open('runs/minigiant_p2.watchdog.json')).get('halted') else 1)\""; then
    fail "the watchdog state is halted (a fault on the last machine): resume only by hand"
fi
if ! as_u "venv/bin/python -c \"import json,sys;sys.exit(0 if json.load(open('runs/minigiant_p2.watchdog.json')).get('paused') else 1)\""; then
    # The last machine was lost without a clean pause: count its training up to the last sync,
    # which is also where its checkpoint and pool stop.
    as_u "venv/bin/python $W --record-pause --at $(jq -r .synced_at /tmp/manifest.json) --updates $(jq -r .updates /tmp/manifest.json) --why 'machine lost without a pause; counted to the last sync'" \
        || fail "could not record the missing pause"
fi
/opt/clash/install_units.sh || fail "systemd units"
systemctl start clash-trainer
for _ in $(seq 1 120); do
    L=$(cat "$REPO/runs/minigiant_p2.current_log" 2>/dev/null)
    [ -n "$L" ] && grep -q "Resumed pipeline #2" "$L" 2>/dev/null && break
    systemctl is-active -q clash-trainer || break; sleep 5
done
grep -q "Resumed pipeline #2" "$L" 2>/dev/null || fail "the trainer did not resume (see $L)"
grep -q "Architecture changed" "$L" && { systemctl stop clash-trainer; fail "the checkpoint did not load strictly (Architecture changed)"; }
systemctl start clash-watchdog clash-guard clash-shutdown-hook clash-sync.timer
sleep 20
systemctl is-active -q clash-watchdog || fail "the watchdog did not stay up (see runs/WATCHDOG.out)"
/opt/clash/sync_state.sh periodic
notify "training resumed" "$(grep 'Resumed pipeline #2' "$L" | cut -c1-200). $(tail -1 "$REPO/runs/WATCHDOG_LOG.md")"
step "done"
