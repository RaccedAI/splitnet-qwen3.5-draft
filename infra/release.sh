#!/usr/bin/env bash
# On the trusted machine, left running: waits until infra/pilot.sh has ended on <role>, then brings that machine home
# and destroys it alone. It first stops the server and the /metrics scrape there: they append to files of the run
# directory, which would then differ from the manifest's checksums. Then collect.sh pull, collect.sh verify <run>
# <role> and vast.sh destroy <run> <role>. A pull or a verify that fails ends it there and the machine stays up; so
# does the machine of a pilot that failed, which never prints its last line.
#   nohup caffeinate -i infra/release.sh <run> <role> > runs/<run>/release-<role>.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:?usage: infra/release.sh <run> <role>} ROLE=${2:?usage: infra/release.sh <run> <role>}
until infra/vast.sh ssh "$RUN" "$ROLE" "grep -q 'pilot $ROLE done' /workspace/run/pilot.log" < /dev/null 2> /dev/null; do
  sleep "${EVERY:-300}"
done
echo "$(date '+%F %T') pilot $ROLE done: releasing draft-$RUN-$ROLE"
# [l]: the pattern must not match the shell that ssh starts for this very command
infra/vast.sh ssh "$RUN" "$ROLE" 'pkill -f "build/bin/[l]lama-server -m"
  kill "$(cat /workspace/run/teacher/scrape.pid 2> /dev/null)" 2> /dev/null; sleep 2; true' < /dev/null
infra/collect.sh pull "$RUN"
infra/collect.sh verify "$RUN" "$ROLE"
infra/vast.sh destroy "$RUN" "$ROLE"
