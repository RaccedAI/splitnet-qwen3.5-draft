#!/usr/bin/env bash
# Stage 7 on the trusted machine: everything comes home and is checked before anything is destroyed.
#   infra/collect.sh pull <run>     each instance writes MANIFEST.sha256 over its /workspace/run, then a last rsync.
#                                   EXCLUDE=<pattern> leaves directories of that name out of both (sync_pull.sh)
#                                   When all of it worked, runs/<run>/PULLED names the instances
#   infra/collect.sh verify <run>   a manifest of every instance in PULLED, sha256 of every manifest line, then the
#                                   inventory of section 9, row by row; stops at the first miss. On success writes
#                                   runs/<run>/VERIFIED, which infra/vast.sh destroy requires (a later pull removes it)
#   infra/collect.sh verify <run> <role>   that instance alone, to release it before the run ends: its manifest and
#                                   checksums, no inventory. Writes VERIFIED.<role>, which destroy <run> <role> requires
set -euo pipefail
cd "$(dirname "$0")/.."
die() { echo "$*" >&2; exit 1; }
cmd=${1:-} RUN=${2:-} ROLE=${3:-}
[ -n "$RUN" ] || die "usage: infra/collect.sh pull <run> | verify <run> [role]"
SK=${SSH_KEY:-}
[ -n "$SK" ] || for SK in ~/.ssh/id_ed25519 ~/.ssh/id_rsa; do [ ! -f "$SK" ] || break; done
sha() { if command -v sha256sum > /dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

pull() {
  local hosts
  rm -f "runs/$RUN"/VERIFIED* "runs/$RUN/PULLED"
  hosts=$(infra/vast.sh hosts "$RUN") || die "could not list the instances of $RUN: nothing was pulled"
  while read -r role host port; do
    [ -n "$role" ] || continue
    # < /dev/null: ssh would read the rest of the list as its input, and only the first instance would be reached
    ssh -i "$SK" -p "$port" -o BatchMode=yes -o UserKnownHostsFile="runs/$RUN/known_hosts" -o ConnectTimeout=20 \
      -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o LogLevel=ERROR "root@$host" \
      'cd /workspace/run && find . -type f ! -name MANIFEST.sha256 ! -name "*.tmp" '"${EXCLUDE:+! -path \"*/$EXCLUDE/*\"}"' -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256' \
      < /dev/null || die "$role: could not write its manifest"
  done <<< "$hosts"
  infra/sync_pull.sh "$RUN" once
  awk 'NF {print $1}' <<< "$hosts" > "runs/$RUN/PULLED"  # the instances whose manifest was written and came home
}

# The inventory: a description and globs under runs/<run>/, each of which must match a file that is not empty. The
# prompt manifest is looked for on an instance: rent ships it to every one, and the rehearsal builds its own there
INVENTORY=(
  "prompt manifest|*/manifest/prompts.jsonl"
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
  local d="runs/$RUN" m row what g gs f found role
  [ -d "$d" ] || die "no $d"
  rm -f "$d/VERIFIED${ROLE:+.$ROLE}"
  [ -f "$d/PULLED" ] || die "no $d/PULLED: the last infra/collect.sh pull $RUN did not finish; run it again"
  [ -z "$ROLE" ] || grep -qxF "$ROLE" "$d/PULLED" || die "no $ROLE instance in the last pull of $RUN"
  while read -r role; do  # an instance without a manifest at home was never checked, and destroy would remove it
    m=$d/$role/MANIFEST.sha256
    [ -z "$role" ] || [ -f "$m" ] || die "MISSING: $m, the manifest of the $role instance"
  done < "$d/PULLED"
  for m in "$d"/${ROLE:-*}/MANIFEST.sha256; do
    [ -f "$m" ] || die "no MANIFEST.sha256 under $d/*/: run infra/collect.sh pull $RUN"
    (cd "$(dirname "$m")" && sha --quiet -c MANIFEST.sha256) || die "FAILED: $m lists a file that is missing or differs"
    echo "ok   $(grep -c . "$m") files of $m"
  done
  if [ -n "$ROLE" ]; then
    date -u '+%FT%TZ' > "$d/VERIFIED.$ROLE"
    echo "verified: every file of $ROLE matches its manifest. Safe to destroy that instance."
    return
  fi
  for row in "${INVENTORY[@]}"; do
    what=${row%%|*}
    read -r -a gs <<< "${row#*|}"
    for g in "${gs[@]}"; do
      found=
      # shellcheck disable=SC2231
      for f in "$d"/$g; do [ ! -s "$f" ] || { found=$f; break; }; done
      [ -n "$found" ] || die "MISSING or empty: $what ($g under $d)"
    done
    echo "ok   $what"
  done
  date -u '+%FT%TZ' > "$d/VERIFIED"
  echo "verified: every file matches its manifest and every row of the inventory is here. Safe to destroy."
}

case $cmd in pull | verify) $cmd ;; *) die "usage: infra/collect.sh pull <run> | verify <run> [role]" ;; esac
