#!/usr/bin/env bash
# On the trusted machine, for the whole run: pulls /workspace/run of every draft-<run>-* instance into
# runs/<run>/<role>/ now and then every 15 minutes, so a machine that disappears takes at most that much work with it.
#   infra/sync_pull.sh <run> [minutes]        (leave it running in a tmux or nohup)
#   infra/sync_pull.sh <run> once             one pull, as collect.sh's
# EXCLUDE=<pattern> leaves out what matches it (rsync's --exclude), as collect.sh leaves it out of the manifest: the
# checkpoints an arm keeps only until they are replayed (EXCLUDE='ckpt-*'), 3 GB each
# Pushing data the other way (rollouts to the trainer) goes the same way: rsync from runs/<run>/teacher/rollouts/ to
# the trainer's /workspace/run/rollouts/.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:?usage: infra/sync_pull.sh <run> [minutes|once]}
EVERY=${2:-15}
SK=${SSH_KEY:-}
[ -n "$SK" ] || for SK in ~/.ssh/id_ed25519 ~/.ssh/id_rsa; do [ ! -f "$SK" ] || break; done

pull() {
  local role host port rc=0
  while read -r role host port; do
    [ -n "$role" ] || continue
    mkdir -p "runs/$RUN/$role"
    rsync -a --partial --exclude '*.tmp' ${EXCLUDE:+--exclude "$EXCLUDE"} -e "ssh -i $SK -p $port -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
      -o UserKnownHostsFile=runs/$RUN/known_hosts -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
      -o LogLevel=ERROR" \
      "root@$host:/workspace/run/" "runs/$RUN/$role/" || { echo "$(date '+%F %T') pull of $role ($host:$port) failed" >&2; rc=1; }
  done < <(infra/vast.sh hosts "$RUN")
  echo "$(date '+%F %T') pulled $RUN: $(du -sh "runs/$RUN" | cut -f1)"
  return $rc
}

if [ "$EVERY" = once ]; then pull; exit; fi
while :; do
  pull || true
  sleep $((EVERY * 60))
done
