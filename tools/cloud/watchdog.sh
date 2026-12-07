#!/bin/bash
# clash-watchdog.service: the phase-2 watchdog, with --resume while the state holds a pause
# record (the trainer is already up: bootstrap.sh starts this only after "Resumed pipeline #2").
set -u
. /etc/clash-cloud.env
cd "$REPO" || exit 1
if venv/bin/python -c 'import json, sys; sys.exit(0 if json.load(open("runs/minigiant_p2.watchdog.json")).get("paused") else 1)'; then
    exec venv/bin/python -u runs/tools_scratch/phase2_watchdog.py --resume
fi
exec venv/bin/python -u runs/tools_scratch/phase2_watchdog.py
