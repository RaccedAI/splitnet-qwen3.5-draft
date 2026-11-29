#!/usr/bin/env bash
# Stages 2 and 3 on the rented machines, once their bootstrap has ended. Every step resumes, so after a fix ship the
# code again (rehearse.sh's header shows how) and rerun it. Started from the trusted machine:
#   infra/vast.sh ssh <run> teacher 'nohup bash /workspace/draft/infra/pilot.sh teacher > /workspace/run/pilot.log 2>&1 < /dev/null &'
#   infra/vast.sh ssh <run> trainer 'nohup bash /workspace/draft/infra/pilot.sh trainer > /workspace/run/pilot.log 2>&1 < /dev/null &'
# teacher: G0 on the downloaded files, the calibration (it stops here if G2 fails), the eval and transfer rollouts, then
#          TOKENS (default 2e6) of train. SLOTS=1,4,8,16 calibrates a server that was started with 16 slots
# trainer: once the trusted machine has pushed it the rollouts: replay of the stock 0.8B, the sweep and learning
#          curve, replay of the sweep's best checkpoint
# Its last line, "pilot <role> done", is what infra/release.sh waits for.
set -euo pipefail
cd /workspace/draft
source versions.env
R=/workspace/run M=/workspace/models
export PATH=$HOME/.local/bin:$PATH
dk() { echo "== $(date '+%F %T') draftkit $*"; .venv/bin/draftkit "$@"; }
py() { .venv/bin/python -c "import json, sys; print(json.load(open(sys.argv[1]))$2)" "$1"; }

case ${1:-} in
  teacher)
    SLOTS=${SLOTS:-1,4,8,16,32}
    until curl -fsS 127.0.0.1:8080/health > /dev/null 2>&1; do sleep 15; done
    dk vocab-check "$M"/target/*/*-00001-of-*.gguf "$M/stock/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf"
    [ "$(py "$R/teacher/calibration/calibration.json" "['g2']" 2> /dev/null)" = True ] ||
      dk teacher calibrate --slots "$SLOTS" --out "$R/teacher/calibration"  # exits non-zero if G2 fails
    slots=$(py "$R/teacher/calibration/calibration.json" "['best']['slots']")
    [ "$slots" = "${SLOTS##*,}" ] || bash infra/bootstrap_teacher.sh serve "$slots"  # the server has the list's last
    dk teacher rollout --split eval,transfer --slots "$slots" --out "$R/rollouts"
    dk teacher rollout --split train --tokens "${TOKENS:-2e6}" --slots "$slots" --out "$R/rollouts"
    ;;
  trainer)
    [ -f "$R/replay/stock/score.json" ] ||
      dk replay --draft "$DRAFT_REPO" --revision "$DRAFT_REV" --out "$R/replay/stock"
    dk train configs/train.yaml --sweep pilot --out "$R/train"
    dk replay --draft "$R/train/$(py "$R/train/sweep.json" "['best']['checkpoint']")" --out "$R/replay/pilot"
    ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
echo "== $(date '+%F %T') pilot $1 done"
