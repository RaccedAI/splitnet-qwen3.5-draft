#!/usr/bin/env bash
# Stage 7 on the trusted machine: everything comes home and is checked before anything is destroyed.
#   infra/collect.sh pull <run>     each instance writes MANIFEST.sha256 over its /workspace/run, then a last rsync
#   infra/collect.sh verify <run>   sha256 of every manifest line, then the inventory of section 9, row by row; stops
#                                   at the first miss. On success writes runs/<run>/VERIFIED, which infra/vast.sh
#                                   destroy requires (a later pull removes it)
set -euo pipefail
cd "$(dirname "$0")/.."
die() { echo "$*" >&2; exit 1; }
cmd=${1:-} RUN=${2:-}
[ -n "$RUN" ] || die "usage: infra/collect.sh pull|verify <run>"
SK=${SSH_KEY:-}
[ -n "$SK" ] || for SK in ~/.ssh/id_ed25519 ~/.ssh/id_rsa; do [ ! -f "$SK" ] || break; done
sha() { if command -v sha256sum > /dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

pull() {
  rm -f "runs/$RUN/VERIFIED"
  while read -r role host port; do
    [ -n "$role" ] || continue
    ssh -i "$SK" -p "$port" -o BatchMode=yes -o UserKnownHostsFile="runs/$RUN/known_hosts" -o ConnectTimeout=20 \
      -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o LogLevel=ERROR "root@$host" \
      'cd /workspace/run && find . -type f ! -name MANIFEST.sha256 ! -name "*.tmp" -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256' ||
      die "$role: could not write its manifest"
  done < <(infra/vast.sh hosts "$RUN")
  infra/sync_pull.sh "$RUN" once
}

# The inventory: a description and globs under runs/<run>/, of which at least one file must exist
INVENTORY=(
  "prompt manifest|manifest/prompts.jsonl */manifest/prompts.jsonl"
  "offers rented|manifest/offers.jsonl"
  "versions, pip freeze, llama-server --help, model checksums|*/manifest/versions.env */manifest/pip-freeze-*.txt */manifest/models-*.sha256"
  "train rollouts|*/rollouts/train/*.parquet"
  "eval rollouts|*/rollouts/eval/*.parquet"
  "transfer rollouts|*/rollouts/transfer/*.parquet"
  "teacher logs, calibration, metrics scrapes|*/teacher/calibration/calibration.json */teacher/metrics.log"
  "training configs, metrics and checkpoints|*/train/*/metrics.jsonl"
  "checkpoints|*/train/*/ckpt-*/model.safetensors"
  "the draft in bf16|*/export/draft-bf16.gguf"
  "the draft in Q8_0|*/export/draft-Q8_0.gguf"
  "the draft in Q4_K_M|*/export/draft-Q4_K_M.gguf"
  "the quantisation check|*/export/check.json"
  "replay: per-position acceptance and tau tables|*/replay/*/tau.csv"
  "level 2: requests, counters, logs|*/bench/*/done.json"
  "mesh trace chunks and projection|mesh/summary.json mesh/project.json"
  "the report|../../reports/$RUN/report.md"
)

verify() {
  local d="runs/$RUN" m row what globs found
  [ -d "$d" ] || die "no $d"
  rm -f "$d/VERIFIED"
  for m in "$d"/*/MANIFEST.sha256; do
    [ -f "$m" ] || die "no MANIFEST.sha256 under $d/*/: run infra/collect.sh pull $RUN"
    (cd "$(dirname "$m")" && sha --quiet -c MANIFEST.sha256) || die "FAILED: $m lists a file that is missing or differs"
    echo "ok   $(grep -c . "$m") files of $m"
  done
  for row in "${INVENTORY[@]}"; do
    what=${row%%|*} globs=${row#*|} found=
    for g in $globs; do
      # shellcheck disable=SC2086
      found=$(cd "$d" && ls -d $g 2> /dev/null | head -n 1) && [ -n "$found" ] && break
    done
    [ -n "$found" ] || die "MISSING: $what ($globs under $d)"
    echo "ok   $what"
  done
  date -u '+%FT%TZ' > "$d/VERIFIED"
  echo "verified: every file matches its manifest and every row of the inventory is here. Safe to destroy."
}

case $cmd in pull | verify) $cmd ;; *) die "usage: infra/collect.sh pull|verify <run>" ;; esac
