#!/usr/bin/env bash
# Stages 2 and 3 on the rented machines, once their bootstrap has ended. Every step resumes, so after a fix ship the
# code again (rehearse.sh's header shows how) and rerun it. Started from the trusted machine:
#   infra/vast.sh ssh <run> teacher 'nohup bash /workspace/draft/infra/pilot.sh teacher > /workspace/run/pilot.log 2>&1 < /dev/null &'
#   infra/vast.sh ssh <run> trainer 'nohup bash /workspace/draft/infra/pilot.sh trainer > /workspace/run/pilot.log 2>&1 < /dev/null &'
# teacher: G0 on the downloaded files, the calibration (it stops here if G2 fails), the eval and transfer rollouts, then
#          TOKENS (default 2e6) of train. SLOTS=1,4,8,16 calibrates a server that was started with 16 slots.
#          HELD (default eval,transfer): the held-out splits; RUN_CONFIG (default configs/run.pilot.yaml); UNTIL (epoch
#          seconds): no train shard starts that would end after it. manifest/continuity.jsonl, if there, is recorded
#          first into $R/continuity
# trainer: once the trusted machine has pushed it the rollouts: replay of the stock 0.8B, the sweep and learning
#          curve, replay of the sweep's best checkpoint
# trainer, trainer2, ... with ARMS=a1-lk,a2-mix (arms of TRAIN_CONFIG, default configs/train.flash3.yaml): run flash-3,
#          each step left out if its output is there. The trusted machine pushes first: flash-3's rollouts to
#          $R/rollouts/, flash-1's train shards into $R/rollouts/train/ under names that do not collide
#          (flash1-00000.parquet), and flash-1's eval and transfer splits to $R/rollouts-old/. Then, all of it with
#          TRITON_F32_DEFAULT=ieee: infra/gate_grad.py into $R/gate_grad.json (if it fails the pilot goes on); with
#          BASELINES=1 the stock 0.8B and the stock 2B over the old held-out sets and the new ($R/replay/stock-old,
#          stock-new, stock2b-old, stock2b-new; the pilot goes on without the 2B's); draftkit train --arms; each
#          arm's last step and averaged weights over both ($R/replay/<arm>-last-old, -last-new, -ema-old, -ema-new);
#          and each checkpoint an arm kept (keep in the config: train/<arm>/ckpt-<step>) the same way, into
#          $R/replay/<arm>-<step>-old and -new, its weights deleted once both are there. final and final-ema stay:
#   infra/vast.sh ssh <run> trainer2 'ARMS=a7-old6,a8-all24 nohup bash /workspace/draft/infra/pilot.sh trainer2 > /workspace/run/pilot.log 2>&1 < /dev/null &'
# live:    run live-1, the target in a stock llama-server with and without a draft (configs/bench.live.yaml), once
#          the trusted machine has pushed the published draft to /workspace/models/draft/. The pinned tag first: no
#          draft, the draft and the stock one, which must finish. Then the target's MTP head, then no draft and the
#          draft again under the newest release (LLAMA_CPP_NEWEST of versions.env), built here. An extra that fails
#          is noted and the pilot goes on. Run live-2 names its own: BENCH (the config), ARMS (must finish), EXTRA
#          (each may fail) and NEWEST (the arms under the newest release; empty for none), all comma-separated:
#   infra/vast.sh ssh <run> live 'nohup bash /workspace/draft/infra/pilot.sh live > /workspace/run/pilot.log 2>&1 < /dev/null &'
# Its last line, "pilot <role> done", is what infra/release.sh waits for.
set -euo pipefail
cd /workspace/draft
source versions.env
R=/workspace/run M=/workspace/models
export PATH=$HOME/.local/bin:$PATH
dk() { echo "== $(date '+%F %T') draftkit $*"; .venv/bin/draftkit "$@"; }
py() { .venv/bin/python -c "import json, sys; print(json.load(open(sys.argv[1]))$2)" "$1"; }
# replays <name> <draft> [revision]: the draft over the old held-out sets and over the new, into $R/replay/<name>-old
# and <name>-new; one that has its score.json is not made again
replays() {
  [ -f "$R/replay/$1-old/score.json" ] || dk replay --draft "$2" ${3:+--revision "$3"} --rollouts "$R/rollouts-old" \
    --split eval,transfer --profiles configs/prompts.yaml --out "$R/replay/$1-old"
  [ -f "$R/replay/$1-new/score.json" ] || dk replay --draft "$2" ${3:+--revision "$3"} --rollouts "$R/rollouts" \
    --split eval,test,transfer --profiles configs/prompts.flash3.yaml --out "$R/replay/$1-new"
}

case ${1:-} in
  teacher)
    SLOTS=${SLOTS:-1,4,8,16,32} RC=${RUN_CONFIG:-configs/run.pilot.yaml}
    until curl -fsS 127.0.0.1:8080/health > /dev/null 2>&1; do sleep 15; done
    dk vocab-check "$M"/target/*/*-00001-of-*.gguf "$M/stock/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf"
    [ "$(py "$R/teacher/calibration/calibration.json" "['g2']" 2> /dev/null)" = True ] ||
      dk teacher calibrate --run-config "$RC" --slots "$SLOTS" --out "$R/teacher/calibration"  # non-zero if G2 fails
    slots=$(py "$R/teacher/calibration/calibration.json" "['best']['slots']")
    [ "$slots" = "${SLOTS##*,}" ] || bash infra/bootstrap_teacher.sh serve "$slots"  # the server has the list's last
    [ ! -f "$R/manifest/continuity.jsonl" ] || dk teacher rollout --run-config "$RC" --split eval --slots "$slots" \
      --manifest "$R/manifest/continuity.jsonl" --out "$R/continuity"
    dk teacher rollout --run-config "$RC" --split "${HELD:-eval,transfer}" --slots "$slots" --out "$R/rollouts"
    dk teacher rollout --run-config "$RC" --split train --tokens "${TOKENS:-2e6}" ${UNTIL:+--until "$UNTIL"} \
      --slots "$slots" --out "$R/rollouts"
    ;;
  trainer*)
    if [ -z "${ARMS:-}" ]; then
      [ -f "$R/replay/stock/score.json" ] ||
        dk replay --draft "$DRAFT_REPO" --revision "$DRAFT_REV" --out "$R/replay/stock"
      dk train configs/train.yaml --sweep pilot --out "$R/train"
      dk replay --draft "$R/train/$(py "$R/train/sweep.json" "['best']['checkpoint']")" --out "$R/replay/pilot"
    else
      TC=${TRAIN_CONFIG:-configs/train.flash3.yaml}
      # fla 0.6.0 can get the gates' float32 gradient wrong under Triton's default mode; gate_grad.py measures it
      export TRITON_F32_DEFAULT=ieee
      [ -f "$R/gate_grad.json" ] || { echo "== $(date '+%F %T') gate_grad.py"; .venv/bin/python infra/gate_grad.py \
        "$TC" --rollouts "$R/rollouts" --out "$R/gate_grad.json"; } || echo "== no gate_grad.json: the pilot goes on"
      if [ "${BASELINES:-}" = 1 ]; then
        replays stock "$DRAFT_REPO" "$DRAFT_REV"
        replays stock2b "$DRAFT2B_REPO" "$DRAFT2B_REV" || echo "== a replay of the stock 2B failed: the pilot goes on"
      fi
      for a in ${ARMS//,/ }; do  # an arm, then its replays: a machine the clock stops leaves whole arms behind
        [ -f "$R/train/$a/result.json" ] ||  # an arm that has its result.json has its final and final-ema
          dk train "$TC" --arms "$a" --rollouts "$R/rollouts" --eval-old "$R/rollouts-old" \
            --profiles configs/prompts.flash3.yaml --out "$R/train"
        replays "$a-last" "$R/train/$a/final"
        replays "$a-ema" "$R/train/$a/final-ema"
        for c in "$R/train/$a"/ckpt-*; do  # the checkpoints an arm kept: 3 GB each, wanted for their replays only
          [ -d "$c" ] || continue
          n=$a-${c##*-}
          replays "$n" "$c"
          [ ! -f "$R/replay/$n-old/score.json" ] || [ ! -f "$R/replay/$n-new/score.json" ] ||
            { echo "== $(date '+%F %T') $n has both its replays: $c is deleted"; rm -r "$c"; }
        done
      done
    fi
    ;;
  live)
    B=${BENCH:-configs/bench.live.yaml} N=/workspace/llama.cpp-$LLAMA_CPP_NEWEST
    EXTRA=${EXTRA-mtp} NEWEST=${NEWEST-none,draft-n4}
    ls "$M"/draft/*-Q4_K_M.gguf > /dev/null  # the pushed draft: found missing now, not after the no-draft arm
    dk bench "$B" --arms "${ARMS:-none,draft-n4,stock-n4}" --out "$R/bench"
    for a in ${EXTRA//,/ }; do
      dk bench "$B" --arms "$a" --out "$R/bench" || echo "== the $a arm failed: the pilot goes on"
    done
    [ -z "$NEWEST" ] || { { [ -x "$N/build/bin/llama-server" ] || {  # the bootstrap's build, of the other tag and of the server alone
        git clone --depth 1 --branch "$LLAMA_CPP_NEWEST" https://github.com/ggml-org/llama.cpp "$N" &&
        cmake -S "$N" -B "$N/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_CURL=OFF \
          -DCMAKE_BUILD_TYPE=Release && cmake --build "$N/build" -j "$(nproc)" --target llama-server; }; } &&
      sed "s|/workspace/llama.cpp/|$N/|" "$B" > "$R/bench.newest.yaml" &&  # the same bench, the other server
      dk bench "$R/bench.newest.yaml" --arms "$NEWEST" --out "$R/bench-newest"; } ||
      echo "== the newest release did not run: the pilot goes on"
    ;;
  *) sed -n '2,31p' "$0"; exit 2 ;;
esac
echo "== $(date '+%F %T') pilot $1 done"
