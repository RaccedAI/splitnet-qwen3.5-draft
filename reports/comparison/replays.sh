#!/usr/bin/env bash
# Draft-1 (flash-1's mix-lr1e-05/ckpt-000120) where no pilot had read it: over flash-3's held-out sets, over flash-1's
# own with the draft temperatures of rule C (both float32, in PyTorch), and as the files the kit exports (llama.cpp).
#   caffeinate -i bash reports/comparison/replays.sh    # from the repository root, the SSD connected; 2 h 17 min
# Everything lands in runs/comparison (on the SSD). A step that finished is skipped, so it can be run again.
# The two PyTorch replays run one after the other: two at once thrash this Mac. The files' chain is light and runs
# beside them.
set -u
CKPT=runs/flash-1/trainer/train/mix-lr1e-05/ckpt-000120
OUT=runs/comparison
NEW=runs/flash-3/teacher/rollouts   # eval, test and transfer of flash-3; its train text is the importance matrix's
OLD=runs/flash-1/teacher/rollouts   # eval and transfer of flash-1
MODEL_DIR=${DRAFT_MODEL_DIR:-../splitmeshai/models/Qwen3.8-Flash-Next-Q4_K_M}   # the target's tokenizer and template
export LLAMA_CPP=/Volumes/PortableSSD/draft-runs/llama.cpp   # the pinned tag, built with llama-imatrix and gguf-topk
mkdir -p "$OUT/replay" "$OUT/log"

step() {  # a name and a command: its output to a log, its exit code to chain.log; a finished step is not run again
  local name=$1 rc
  shift
  [ -f "$OUT/log/$name.done" ] && return 0
  echo "$(date '+%F %T') start $name" >> "$OUT/log/chain.log"
  "$@" > "$OUT/log/$name.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') exit $rc $name" >> "$OUT/log/chain.log"
  [ $rc -eq 0 ] && touch "$OUT/log/$name.done"
  return $rc
}

(
  step draft1-new uv run draftkit replay --draft $CKPT --rollouts $NEW --split eval,test,transfer \
    --profiles configs/prompts.flash3.yaml --out $OUT/replay/draft1-new
  step draft1-f32-old uv run draftkit replay --draft $CKPT --rollouts $OLD --out $OUT/replay/draft1-f32-old
) &
(
  step export uv run draftkit export --checkpoint $CKPT --out $OUT/export/draft1 --llama-cpp $LLAMA_CPP \
    --model-dir "$MODEL_DIR" --rollouts $OLD --calib $NEW || exit 1
  for q in Q4_K_M Q8_0; do   # the export also writes draft-bf16.gguf, which was not replayed
    n=$q
    [ $q = Q4_K_M ] && n=Q4_K_M-mix   # the kit's Q4_K_M has a matrix and today's mix: flash-3's name for it
    step draft1-$n-test uv run draftkit replay --draft $OUT/export/draft1/draft-$q.gguf --rollouts $NEW --split test \
      --profiles configs/prompts.flash3.yaml --out $OUT/replay/draft1-$n-test
    step draft1-$n-old uv run draftkit replay --draft $OUT/export/draft1/draft-$q.gguf --rollouts $OLD \
      --out $OUT/replay/draft1-$n-old
  done
) &
wait
echo "$(date '+%F %T') done" >> "$OUT/log/chain.log"
