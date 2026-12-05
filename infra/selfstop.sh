#!/usr/bin/env bash
# On a rented machine: stops this instance at a time (date +%s) with the key vast.ai gives every instance, in case the
# trusted machine is asleep or offline when infra/release.sh is due. A stopped instance bills its disk only, and
# keeps it, until infra/vast.sh destroy. Armed from the trusted machine right after the rental:
#   infra/vast.sh ssh <run> <role> 'nohup bash /workspace/draft/infra/selfstop.sh <t> > /workspace/selfstop.log 2>&1 < /dev/null &'
# Its first line in the log is the instance's status as that key reads it: the key works. The stop itself cannot be
# tried without stopping the machine.
set -euo pipefail
at=${1:?usage: infra/selfstop.sh <epoch seconds>}
# the key and the id are in PID 1's environment, not in an ssh shell's
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^CONTAINER_(API_KEY|ID)=[A-Za-z0-9_.-]+$')"
api() { curl -fsS --max-time 60 --retry 3 -X "$1" -H "Authorization: Bearer $CONTAINER_API_KEY" \
  -H 'Content-Type: application/json' "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/" "${@:2}"; }
echo "instance $CONTAINER_ID: $(api GET | grep -o '"actual_status": *"[a-z]*"' | head -n 1); stops itself at $(date -d "@$at" '+%F %T')"
while [ "$(date +%s)" -lt "$at" ]; do sleep 60; done
api PUT -d '{"state": "stopped"}'
