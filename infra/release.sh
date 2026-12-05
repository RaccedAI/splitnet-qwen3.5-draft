#!/usr/bin/env bash
# On the trusted machine, left running: waits until infra/pilot.sh has ended on <role>, then brings that machine home
# and destroys it alone. It first stops the pilot (which a release by the clock finds still running), the server and
# the /metrics scrape there: they write to files of the run directory, which would then differ from the manifest's
# checksums. Then collect.sh pull, collect.sh verify <run> <role> and vast.sh destroy <run> <role>. A pull or a verify
# that fails ends it there and the machine stays up; so does the machine of a pilot that failed, which never prints
# its last line.
#   nohup caffeinate -i infra/release.sh <run> <role> > runs/<run>/release-<role>.log 2>&1 &
# A budget agreed beforehand, as times (date +%s) rather than dollars:
#   STOP_AT=<t>   release at t even if the pilot has not ended: what is recorded by then comes home, checked
#   HARD_AT=<t>   the stop. A release that failed is tried again every EVERY seconds until t; then, after one more
#                 pull, the machine is stopped and not destroyed: its GPUs are no longer billed and its disk, with
#                 whatever did not come home or did not verify, is kept until someone destroys it.
#                 Set it early by the time a release takes (half an hour).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:?usage: infra/release.sh <run> <role>} ROLE=${2:?usage: infra/release.sh <run> <role>}
past() { [ -n "${1:-}" ] && [ "$(date +%s)" -ge "$1" ]; }
release() {
  # [l]: the pattern must not match the shell that ssh starts for this very command. The pilot first, so that it
  # starts nothing more, then what it was running
  # nvidia-smi: the one draftkit bench starts beside each server, which outlives a bench that is killed
  infra/vast.sh ssh "$RUN" "$ROLE" 'pkill -f "infra/[p]ilot.sh"; pkill -f "bin/[d]raftkit"; pkill -f "build/bin/[l]lama-server -m"
    pkill -f "[n]vidia-smi --query-gpu"
    kill "$(cat /workspace/run/teacher/scrape.pid 2> /dev/null)" 2> /dev/null; sleep 2; true' < /dev/null || true
  infra/collect.sh pull "$RUN" && infra/collect.sh verify "$RUN" "$ROLE" && infra/vast.sh destroy "$RUN" "$ROLE"
}
echo "$(date '+%F %T') waiting for the pilot on draft-$RUN-$ROLE; now $(date +%s), STOP_AT=${STOP_AT:-none}, HARD_AT=${HARD_AT:-none}"
until infra/vast.sh ssh "$RUN" "$ROLE" "grep -q 'pilot $ROLE done' /workspace/run/pilot.log" < /dev/null 2> /dev/null ||
  past "${STOP_AT:-}" || past "${HARD_AT:-}"; do
  sleep "${EVERY:-300}"
done
echo "$(date '+%F %T') releasing draft-$RUN-$ROLE"
if release; then exit 0; fi
[ -n "${HARD_AT:-}" ] || exit 1
until past "$HARD_AT"; do
  sleep "${EVERY:-300}"
  if release; then exit 0; fi
done
echo "$(date '+%F %T') the stop is reached and the release has not passed: stopping draft-$RUN-$ROLE, its disk kept" >&2
infra/sync_pull.sh "$RUN" once || true
infra/vast.sh stop "$RUN" "$ROLE"
