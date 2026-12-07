#!/bin/bash
# clash-guard.service: polls the instance metadata every 5 s for a spot interruption
# notice (two minutes' warning) and pauses the run cleanly when one appears. The
# shutdown hook (clash-shutdown-hook.service) covers every other way the machine
# goes away: a console terminate, the ASG scaling to 0, a reboot.
set -u
MD=http://169.254.169.254/latest
while true; do
    TOKEN=$(curl -s --max-time 2 -X PUT "$MD/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
    CODE=$(curl -s --max-time 2 -o /run/clash-instance-action -w '%{http_code}' -H "X-aws-ec2-metadata-token: $TOKEN" \
           "$MD/meta-data/spot/instance-action")
    if [ "$CODE" = 200 ]; then
        /opt/clash/pause.sh "spot interruption notice $(cat /run/clash-instance-action)"
        exec sleep infinity
    fi
    sleep 5
done
