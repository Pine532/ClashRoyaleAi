#!/bin/bash
# Writes the systemd units for train mode (bootstrap.sh starts them in order).
#   clash-trainer        trainer.sh as ubuntu; stop = SIGINT to the trainer only (it saves)
#   clash-watchdog       phase2_watchdog.py, with --resume while the state holds a pause record
#   clash-guard          spot_guard.sh: the two-minute spot notice -> pause.sh
#   clash-shutdown-hook  pause.sh on any shutdown, before the trainer and the network go down
#   clash-sync.timer     sync_state.sh every 10 min: S3, heartbeat metric, alerts
set -eu
. /etc/clash-cloud.env
cat > /etc/systemd/system/clash-trainer.service <<EOF
[Unit]
Description=Clash phase-2 trainer
After=network-online.target
[Service]
User=ubuntu
Environment=AWS_DEFAULT_REGION=$REGION
ExecStart=/opt/clash/trainer.sh
KillSignal=SIGINT
KillMode=mixed
TimeoutStopSec=90
Restart=no
EOF
cat > /etc/systemd/system/clash-watchdog.service <<EOF
[Unit]
Description=Clash phase-2 watchdog
After=clash-trainer.service
[Service]
User=ubuntu
WorkingDirectory=$REPO
Environment=AWS_DEFAULT_REGION=$REGION WD_REPO=$REPO
ExecStart=/opt/clash/watchdog.sh
StandardOutput=append:$REPO/runs/WATCHDOG.out
StandardError=append:$REPO/runs/WATCHDOG.out
Restart=no
EOF
cat > /etc/systemd/system/clash-guard.service <<EOF
[Unit]
Description=Clash spot interruption guard
[Service]
ExecStart=/opt/clash/spot_guard.sh
Restart=always
EOF
cat > /etc/systemd/system/clash-shutdown-hook.service <<EOF
[Unit]
Description=Clash: pause the run before the machine goes down
Wants=network-online.target
After=network-online.target clash-trainer.service clash-watchdog.service
[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/true
ExecStop=/opt/clash/pause.sh "machine shutting down"
TimeoutStopSec=110
EOF
cat > /etc/systemd/system/clash-sync.service <<EOF
[Unit]
Description=Clash: sync the run's state to S3
[Service]
Type=oneshot
ExecStart=/opt/clash/sync_state.sh periodic
EOF
cat > /etc/systemd/system/clash-sync.timer <<EOF
[Unit]
Description=Clash: sync every 10 minutes
[Timer]
OnActiveSec=10min
OnUnitActiveSec=10min
[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
