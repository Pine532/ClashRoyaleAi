#!/bin/bash
# The free check before any billed minute: bootstrap.sh and the pause/resume machinery on an
# Ubuntu 24.04 arm64 container with systemd, on the Mac (Docker; OrbStack here), against a fake S3.
#
#   run_container_test.sh prepare WORK      the paused run into WORK/s3 (pack_state.sh --to-dir), image built
#   run_container_test.sh boot WORK NAME train|bench   a fresh "instance": the user data's steps, then bootstrap.sh
#   run_container_test.sh exec NAME CMD...  a command inside it, as root
#   run_container_test.sh kill NAME         the machine lost with no notice (docker kill -s KILL)
#
# The container sees only WORK/s3 (as /fake_s3) and a pip/uv cache. The repo path inside it is
# the Mac's path, but nothing of the Mac is mounted there: the guard below checks it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE=clash-cloud-test
cmd="${1:?prepare|boot|exec|kill}"; shift
case "$cmd" in
prepare)
    WORK="${1:?work folder}"; mkdir -p "$WORK/cache"
    "$HERE/../pack_state.sh" --to-dir "$WORK/s3"
    docker build -q -t "$IMAGE" "$HERE" ;;
boot)
    WORK="${1:?work folder}"; NAME="${2:?name}"; MODE="${3:?train|bench}"
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    docker run -d --privileged --name "$NAME" --hostname "$NAME" -v "$WORK/s3:/fake_s3" \
        -v "$WORK/cache:/home/ubuntu/.cache" "$IMAGE" >/dev/null
    sleep 3
    REPO=$(python3 -c "import json;print(json.load(open('$WORK/s3/state/MANIFEST.json'))['repo'])")
    docker exec "$NAME" bash -c "test ! -e '$(dirname "$REPO")'" || { echo "guard: $(dirname "$REPO") exists in the container"; exit 1; }
    docker exec "$NAME" bash -c "chown -R ubuntu:ubuntu /home/ubuntu/.cache
cat > /etc/clash-cloud.env <<EOT
BUCKET=fake-bucket
REGION=us-east-1
TOPIC_ARN=fake-topic
ASG=fake-asg
EOT
mkdir -p /opt/clash && rsync -a /fake_s3/cloud/ /opt/clash/ && chmod +x /opt/clash/*.sh
/opt/clash/bootstrap.sh $MODE" ;;
exec)
    NAME="${1:?name}"; shift; docker exec "$NAME" bash -c "$*" ;;
kill)
    docker kill -s KILL "${1:?name}" >/dev/null ;;
*)
    sed -n 2,11p "$0"; exit 2 ;;
esac
