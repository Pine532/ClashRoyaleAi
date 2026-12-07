#!/bin/bash
# clash-guard.service, two jobs:
# - polls the instance metadata every 5 s for a spot interruption notice (two minutes' warning) and
#   pauses the run cleanly when one appears;
# - every minute, the runtime cap (the user, 2026-12-07): once the training instances' total runtime
#   (the base read at boot from s3://BUCKET/state/RUNTIME.json, plus this machine's uptime) reaches
#   RUNTIME_LIMIT_HOURS, pauses the run, sets the group to 0 and shuts down, so it cannot outlast the
#   credits. aws_setup.sh train also schedules the group to 0 at the same moment, an AWS-side backstop.
# The shutdown hook (clash-shutdown-hook.service) covers every other way the machine goes away.
set -u
. /opt/clash/cloud.conf
. /etc/clash-cloud.env
export AWS_DEFAULT_REGION="$REGION"
MD=http://169.254.169.254/latest
LIMIT=$(( RUNTIME_LIMIT_HOURS * 3600 ))
BASE=$(cat /var/lib/clash/runtime_base 2>/dev/null || echo 0)
n=0
while true; do
    TOKEN=$(curl -s --max-time 2 -X PUT "$MD/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
    CODE=$(curl -s --max-time 2 -o /run/clash-instance-action -w '%{http_code}' -H "X-aws-ec2-metadata-token: $TOKEN" \
           "$MD/meta-data/spot/instance-action")
    if [ "$CODE" = 200 ]; then
        /opt/clash/pause.sh "spot interruption notice $(cat /run/clash-instance-action)"
        exec sleep infinity
    fi
    n=$(( n + 1 ))
    if [ $(( n % 12 )) = 0 ]; then
        TOTAL=$(( ${BASE%.*} + $(cut -d' ' -f1 /proc/uptime | cut -d. -f1) ))
        if [ "$TOTAL" -ge "$LIMIT" ]; then
            /opt/clash/pause.sh "the ${RUNTIME_LIMIT_HOURS}-hour runtime cap"
            aws autoscaling set-desired-capacity --auto-scaling-group-name "$ASG" --desired-capacity 0 || true
            shutdown -h +1
            exec sleep infinity
        fi
    fi
    sleep 5
done
