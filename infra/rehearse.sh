#!/usr/bin/env bash
# Stage 1 on the rehearsal machine, once its bootstrap serves: stages 2 to 6 at 1% with Qwen3.5-4B as the target.
# Every step resumes, so after a fix ship the code again (over it: rent's copy would delete .venv) and rerun it:
#   COPYFILE_DISABLE=1 tar --no-xattrs -czf - draftkit configs infra tests pyproject.toml uv.lock versions.env |
#     infra/vast.sh ssh <run> rehearsal 'tar -xzf - -C /workspace/draft'
# Started from the trusted machine:
#   infra/vast.sh ssh <run> rehearsal 'nohup bash /workspace/draft/infra/rehearse.sh > /workspace/run/rehearse.log 2>&1 < /dev/null &'
set -euo pipefail
cd /workspace/draft
source versions.env
R=/workspace/run M=/workspace/models
export PATH=$HOME/.local/bin:$PATH
dk() { echo "== $(date '+%F %T') draftkit $*"; .venv/bin/draftkit "$@"; }
py() { .venv/bin/python -c "import json, sys; print(json.load(open(sys.argv[1]))$2)" "$1"; }

if [ ! -f "$R/manifest/prompts.jsonl" ]; then  # stage 0 here when the trusted machine could not download the datasets
  uv sync --frozen --extra train --extra prompts
  dk prompts build configs/prompts.yaml --out "$R/manifest/prompts.jsonl"  # rendered with the 4B's template
fi
until curl -fsS 127.0.0.1:8080/health > /dev/null 2>&1; do sleep 15; done
dk vocab-check "$M/target/$REHEARSAL_GGUF_FILES" "$M/stock/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf"
[ "$(py "$R/teacher/calibration/calibration.json" "['g2']" 2> /dev/null)" = True ] ||
  dk teacher calibrate --slots 1,4,8,16,32 --out "$R/teacher/calibration"  # exits non-zero if G2 fails
slots=$(py "$R/teacher/calibration/calibration.json" "['best']['slots']")
[ "$slots" = 32 ] || ROLE=rehearsal bash infra/bootstrap_teacher.sh serve "$slots"
dk teacher rollout --split eval,transfer --tokens 2e4 --slots "$slots" --out "$R/rollouts"
dk teacher rollout --split train --tokens 2e4 --slots "$slots" --out "$R/rollouts"
pkill -f "build/bin/llama-server -m" || true  # the GPU goes to replay and training; bench starts its own servers
dk replay --draft "$DRAFT_REPO" --revision "$DRAFT_REV" --out "$R/replay/stock"
dk train configs/train.rehearsal.yaml --sweep pilot --out "$R/train"
best=$R/train/$(py "$R/train/sweep.json" "['best']['checkpoint']")
dk replay --draft "$best" --out "$R/replay/pilot"
dk export --checkpoint "$best" --out "$R/export" --target-gguf "$M/target/$REHEARSAL_GGUF_FILES"
dk bench configs/bench.rehearsal.yaml --out "$R/bench"
dk replay --draft "$DRAFT_REPO" --revision "$DRAFT_REV" --rollouts "$R/bench/rollouts" --split bench --out "$R/replay/bench-stock"
dk replay --draft "$best" --rollouts "$R/bench/rollouts" --split bench --out "$R/replay/bench-tuned"
echo "== $(date '+%F %T') rehearsal done"
