#!/usr/bin/env bash
# On the one-card machine of run live-2, before its pilot: one short bench of configs/bench.live2.yaml with other
# server flags or other draft arms, over manifest/sweep.jsonl (prompts the pilot does not time), into $R/tune/<name>.
# What it finds goes into the config's server_flags and the pilot's ARMS by hand.
#   infra/livetune.sh <name> "<server flags, as YAML list items, in place of the config's before -np>" <arms> [max tokens] [profiles]
#   infra/livetune.sh fit-t30 "-t, 30" none 128 greedy          llama.cpp's own fit of the layers, 30 threads
#   infra/livetune.sh ncmoe39 "-ngl, all, -ncmoe, 39, -t, 24" none 128 greedy
#   infra/livetune.sh sweep "-t, 24" none,draft-n4,draft-n8-p95 256
set -euo pipefail
cd /workspace/draft
name=${1:?name} flags=${2:?server flags} arms=${3:?arms} R=/workspace/run
mkdir -p "$R/tune"
sed -e "s|server_flags: \\[.*, -np, 1,|server_flags: [$flags, -np, 1,|" -e 's|prompts.jsonl|sweep.jsonl|' \
  -e "s|max_tokens: 512|max_tokens: ${4:-128}|" ${5:+-e "s|profiles: .*|profiles: [$5]|"} \
  configs/bench.live2.yaml > "$R/tune/$name.yaml"
grep -q 'sweep.jsonl' "$R/tune/$name.yaml" && grep -qF -- "[$flags," "$R/tune/$name.yaml"  # both edits took
.venv/bin/draftkit bench "$R/tune/$name.yaml" --arms "$arms" --out "$R/tune/$name"
