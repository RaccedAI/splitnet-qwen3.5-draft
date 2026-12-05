#!/usr/bin/env bash
# On a rented teacher (infra/vast.sh rent starts it; it resumes if run again). Everything it writes goes under
# /workspace/run, the directory that gets pulled.
#   ROLE=teacher    llama.cpp at the pinned tag with CUDA, the Python environment, the target's Q4_K_M shards and MTP
#                   file and the stock 0.8B GGUFs at their pinned revisions with their sha256, llama-server --help;
#                   then serves the target with NP slots (default 32, for calibration)
#   ROLE=rehearsal  the same with Qwen3.5-4B as the target, plus the trainer's setup: the whole pipeline on one GPU
#   ROLE=vllm       the fast path: vLLM serving the FP8 weights (train shards only)
#   ROLE=live       the teacher's files and llama.cpp at the pinned tag as it is, without the two patches; no server
#                   at the end: infra/pilot.sh live starts one per configuration (run live-1)
# infra/bootstrap_teacher.sh serve <np>   restarts the server with another number of slots
set -euo pipefail
cd /workspace/draft
source versions.env
ROLE=${ROLE:-teacher}
R=/workspace/run M=/workspace/models L=/workspace/llama.cpp
mkdir -p "$R/manifest" "$R/teacher" "$M"
export PATH=$HOME/.local/bin:$PATH HF_HUB_ENABLE_HF_TRANSFER=0

serve() { # the plan's server command, its log and a /metrics scrape a minute into teacher/
  local np=${1:-32} target pid
  pkill -f "$L/build/bin/llama-server -m|bin/vllm serve" 2> /dev/null && sleep 5 || true  # not a shell that names them
  if [ "$ROLE" = vllm ]; then
    nohup .venv/bin/vllm serve "$TARGET_VLLM_REPO" --tensor-parallel-size 2 --enable-expert-parallel \
      --engram-config '{"cpu_offload":true}' --max-num-seqs 128 --max-model-len 8192 --generation-config vllm \
      --max-logprobs 40 --return-tokens-as-token-ids --host 127.0.0.1 --port 8080 > "$R/teacher/vllm-$(date +%s).log" 2>&1 &
  else
    # ls exits 2 when either glob matches nothing (the teacher's shards, or the rehearsal's single file): not fatal
    target=$(ls "$M"/target/*/*-00001-of-*.gguf "$M"/target/*Q4_K_M.gguf 2> /dev/null | head -n 1 || true)
    [ -n "$target" ] || { echo "no target GGUF under $M/target" >&2; exit 1; }
    # --cache-ram 0: the recorder sends cache_prompt false, yet the server saved every finished slot's state (230 MiB,
    # 0.1 s) into its prompt cache: 2.6% of flash-1's recording, and at 64 slots a save of every idle slot per launch
    nohup "$L/build/bin/llama-server" -m "$target" -ngl all -sm layer -np "$np" -c $((np * 4096)) --metrics \
      --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/teacher/server-np$np-$(date +%s).log" 2>&1 &
  fi
  pid=$!
  if ! kill -0 "$(cat "$R/teacher/scrape.pid" 2> /dev/null)" 2> /dev/null; then
    # || true: under set -e and pipefail the first scrape that fails, while the server still loads, would end the loop
    (while :; do curl -fsS 127.0.0.1:8080/metrics 2> /dev/null | sed "s/^/$(date +%s) /" >> "$R/teacher/metrics.log" || true; sleep 60; done) > /dev/null 2>&1 &
    echo $! > "$R/teacher/scrape.pid"
  fi
  until curl -fsS 127.0.0.1:8080/health > /dev/null 2>&1; do  # a server that died, out of memory say, never answers
    kill -0 "$pid" 2> /dev/null || { echo "the server exited before it served: see its log in $R/teacher" >&2; exit 1; }
    sleep 10
  done
  echo "serving on 127.0.0.1:8080 with $np slots"
}

if [ "${1:-}" = serve ]; then serve "${2:-32}"; exit; fi

command -v uv > /dev/null || pip install -q uv || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v cmake > /dev/null && command -v git > /dev/null && command -v rsync > /dev/null ||  # rsync: the pulls
  { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -yqq cmake git rsync; }
uv sync --frozen --extra train
hf() { .venv/bin/hf download "$@"; }

if [ "$ROLE" = vllm ]; then
  uv pip install 'vllm>=0.30'
  hf "$TARGET_VLLM_REPO" > /dev/null  # into the cache vllm serve reads; gated: HF_TOKEN
else
  if [ ! -x "$L/build/bin/llama-server" ]; then
    # The patch: llama-server drops the probabilities of a token that ends mid-character (the text waits for the
    # rest of it), so the top 40 of every split character would be missing; it records them. The topn patch: the
    # same top 40 and log-probs, bit for bit, without an exp over the whole vocabulary for every written token
    [ -d "$L" ] || { git clone --depth 1 --branch "$LLAMA_CPP_TAG" https://github.com/ggml-org/llama.cpp "$L" &&
      { [ "$ROLE" = live ] ||  # a stock server records nothing: manifest/llama-cpp.diff comes out empty
        git -C "$L" apply "$PWD/infra/llama-server-probs.patch" "$PWD/infra/llama-server-topn.patch"; }; }
    cmake -S "$L" -B "$L/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build "$L/build" -j "$(nproc)" --target llama-server llama-quantize llama-perplexity
  fi
  # The GGUFs by infra/fetch.sh, not hf download: that one hung on flash-1's teacher (fetch.sh's header has why)
  if [ "$ROLE" = rehearsal ]; then
    # shellcheck disable=SC2086
    bash infra/fetch.sh "$REHEARSAL_GGUF_REPO" "$REHEARSAL_GGUF_REV" "$M/target" $REHEARSAL_GGUF_FILES
    hf "$REHEARSAL_REPO" tokenizer.json tokenizer_config.json chat_template.jinja config.json --revision "$REHEARSAL_REV" \
      --local-dir "$M/target-dir"
  else
    # shellcheck disable=SC2086
    bash infra/fetch.sh "$TARGET_GGUF_REPO" "$TARGET_GGUF_REV" "$M/target" $TARGET_GGUF_FILES
  fi
  # shellcheck disable=SC2086
  bash infra/fetch.sh "$DRAFT_GGUF_REPO" "$DRAFT_GGUF_REV" "$M/stock" $DRAFT_GGUF_FILES
  (cd "$M" && find target stock target-dir -type f ! -path '*/.cache/*' -print0 | sort -z | xargs -0 sha256sum) > "$R/manifest/models-$ROLE.sha256"
  "$L/build/bin/llama-server" --help > "$R/manifest/llama-server-help.txt" 2>&1 || true
  git -C "$L" diff > "$R/manifest/llama-cpp.diff"  # what was built beyond the tag
fi
cp versions.env "$R/manifest/"
nvidia-smi > "$R/manifest/gpu-$ROLE.txt" 2>&1 || true
uv pip freeze > "$R/manifest/pip-freeze-$ROLE.txt"
[ "$ROLE" != rehearsal ] || bash infra/bootstrap_trainer.sh
echo "bootstrap done"
[ "$ROLE" = live ] || serve "${NP:-32}"
