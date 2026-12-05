#!/usr/bin/env bash
# The run's vast.ai instances, by label only: every instance this rents is labelled draft-<run>-<role>, and destroy
# removes only those whose label starts with draft-<run>-. (splitmeshai's ./vast.sh cleanup destroys every instance on
# the account, mesh consumers included.)
#   infra/vast.sh rent <role> <run>   teacher | trainer | rehearsal | vllm | live. Shows the cheapest fitting offer, its price
#                                     and the role's share of the run's estimate, asks, rents, attaches the key, ships
#                                     this checkout, the run's manifest and the target's tokenizer, starts the bootstrap.
#                                     trainer2, trainer3, ... are more trainers of the run, each under its own label
#                                     MAX_DPH=<$/h> leaves out dearer offers: a price agreed to before (offers last minutes)
#                                     MACHINE=<machine_id> asks for that machine alone: a faster card can cost less in all,
#                                     and the search answers with a different 64 offers each call, so "cheapest" varies
#                                     GPU_RAM=<MB> raises a trainer's (or the rehearsal's) floor of memory per GPU from
#                                     24000, for arms that need a 48 GB card
#                                     GPUS=1 makes live a machine with one card and 160 GB of RAM (run live-2)
#   infra/vast.sh list [run]          id, label, GPU, price, status, ssh command (no run: everything on the account)
#   infra/vast.sh hosts <run>         "role host port" per instance, for sync_pull.sh and collect.sh
#   infra/vast.sh ssh <run> <role> [command...]
#   infra/vast.sh destroy <run> [role]  refuses unless infra/collect.sh verify <run> [role] passed since the last pull
#   infra/vast.sh stop <run> <role>   stops that instance: its GPUs are no longer billed, its disk is kept (and billed)
#                                     until it is destroyed. For a machine whose files could not be brought home
# Env: VAST_API_KEY (default: the file `vastai set api-key` writes), SSH_KEY (default ~/.ssh/id_ed25519, else
# ~/.ssh/id_rsa; its .pub goes to each instance), TARGET_MODEL_DIR (default ../splitmeshai/models/
# Qwen3.8-Flash-Next-Q4_K_M: the mesh's model dir, for the tokenizer and chat template), HF_TOKEN (read-only, only for
# the vllm role's gated FP8 weights). No other credential leaves this machine. Needs curl, jq, rsync.
set -euo pipefail
cd "$(dirname "$0")/.."
source versions.env
die() { echo "$*" >&2; exit 1; }

# vast METHOD PATH [curl args]: one call of the REST API, as splitmeshai's vast.sh makes it; --retry covers its 429s,
# the time limits a stalled connection
vast() { curl -fsS --connect-timeout 15 --max-time 60 --retry 3 -X "$1" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' "https://console.vast.ai/api$2" "${@:3}"; }

# Per role: the server-side filter, a jq test on each offer (vast's units: MB of RAM, Mbit/s, $ per GB, seconds),
# the disk in GB, and the plan's machine-hours for the estimate
role() {
  case $1 in
    teacher)
      Q='{"num_gpus": {"gte": 2, "lte": 4}, "gpu_ram": {"gte": 46000}, "disk_space": {"gte": 400}'
      T='.gpu_ram * .num_gpus >= 150000 and .cpu_ram >= 120000 and .inet_down >= 500 and .inet_up >= 200
         and .inet_down_cost <= 0.01 and .inet_up_cost <= 0.01 and (.reliability2 // .reliability) > 0.98
         and (.duration // 0) >= 4 * 86400'
      DISK=400 HOURS=40 ;;
    trainer | rehearsal)  # inet_up: its checkpoints are pulled
      [ "${GPU_RAM:=24000}" -ge 24000 ] 2> /dev/null || die "GPU_RAM is MB per GPU, 24000 or more, not $GPU_RAM"
      Q='{"num_gpus": {"eq": 1}, "gpu_ram": {"gte": '$GPU_RAM'}, "disk_space": {"gte": 120}'
      T='.cpu_ram >= 48000 and .inet_down >= 200 and .inet_up >= 200 and .inet_down_cost <= 0.01
         and .inet_up_cost <= 0.01 and (.reliability2 // .reliability) > 0.98'
      DISK=120 HOURS=8 ;;
    vllm)
      Q='{"num_gpus": {"eq": 2}, "gpu_ram": {"gte": 140000}, "disk_space": {"gte": 300}'
      T='.cpu_ram >= 96000 and .inet_down >= 500 and .inet_down_cost <= 0.01 and (.reliability2 // .reliability) > 0.98'
      DISK=300 HOURS=8 ;;
    live)  # run live-1, the target in one slot with and without a draft: the teacher's GPUs for hours, not days
      Q='{"num_gpus": {"gte": 2, "lte": 4}, "gpu_ram": {"gte": 46000}, "disk_space": {"gte": 300}'
      T='.gpu_ram * .num_gpus >= 140000 and .cpu_ram >= 120000 and .inet_down >= 300 and .inet_down_cost <= 0.01
         and .inet_up_cost <= 0.01 and (.reliability2 // .reliability) > 0.98'
      DISK=300 HOURS=4
      # GPUS=1 (run live-2): one card of 24 to 32 GB, so that the experts of most layers stay in system memory (the
      # file is 119.6 GB) and a pass of the target is slow enough for a draft to pay
      [ "${GPUS:-}" != 1 ] || {
        # the RAM and the link in the query itself: the search answers with its 64 cheapest, which have neither
        Q='{"num_gpus": {"eq": 1}, "gpu_ram": {"gte": 23000, "lte": 33000}, "cpu_ram": {"gte": 160000},
            "inet_down": {"gte": 500}, "disk_space": {"gte": 240}'
        T='.cpu_cores_effective >= 24 and .inet_down_cost <= 0.01 and .inet_up_cost <= 0.01
           and (.reliability2 // .reliability) > 0.98'
        DISK=240 HOURS=5; } ;;
    *) die "role is teacher, trainer (or trainer2, ...), rehearsal, vllm or live, not $1" ;;
  esac
  [ "$1" != rehearsal ] || HOURS=3
  # Every role trains or may: uv.lock's torch is built for CUDA 13 (a driver of 580 or later) and drops GPUs before
  # Turing, and training runs in bf16 (Ampere or later). CMP cards are mining GPUs with crippled compute. The bootstrap
  # needs Hugging Face and GitHub, which mainland China blocks or throttles.
  Q="$Q"', "cuda_max_good": {"gte": 13.0}, "compute_cap": {"gte": 800}, "cpu_arch": {"eq": "amd64"}, "rentable": {"eq": true},
       "rented": {"eq": false}, "type": "on-demand", "allocated_storage": '$DISK', "order": [["dph_total", "asc"]],
       "limit": 400}'
  T="($T) and (.gpu_name | startswith(\"CMP\") | not) and ((.geolocation // \"\") | endswith(\", CN\") | not)"
}

instances() { # id, label, gpu, gpus, $/h, status, host, port: every instance, or the run's
  local q token= page
  q="select_filters=%7B%7D&order_by=$(jq -rn '[{col: "id", dir: "asc"}] | tojson | @uri')&limit=25"
  while :; do
    page=$(vast GET "/v1/instances/?$q${token:+&after_token=$(jq -rn --arg t "$token" '$t | @uri')}")
    jq -r --arg p "${1:+draft-$1-}" '.instances[]? | select((.label // "") | startswith($p))
      | [.id, .label // "-", .gpu_name // "-", .num_gpus // 0, (.dph_total // 0 | . * 1000 | round / 1000),
         .actual_status // "-", .ssh_host // "-", .ssh_port // "-"] | @tsv' <<< "$page"
    token=$(jq -r '.next_token // empty' <<< "$page")
    [ -n "$token" ] || break
  done
}

ssh_opts() {
  SSH_OPTS=(-i "$SK" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="runs/$1/known_hosts"
    -o ConnectTimeout=10 -o ServerAliveInterval=15 -o LogLevel=ERROR)
}

record() { mkdir -p "runs/$1/manifest" && echo "$2" >> "runs/$1/manifest/offers.jsonl"; }

rent() {
  local r=${1:-} run=${2:-} kind offers offer id info st host port body tdir=${TARGET_MODEL_DIR:-../splitmeshai/models/Qwen3.8-Flash-Next-Q4_K_M}
  [[ $run =~ ^[a-z0-9-]{1,40}$ ]] || die "usage: infra/vast.sh rent <role> <run>   (run: lowercase letters, digits, -)"
  kind=$r
  [[ ! $r =~ ^trainer[0-9]+$ ]] || kind=trainer  # trainer2, ...: a trainer in all but its label, draft-<run>-<role>
  role "$kind"
  [ -f "runs/$run/manifest/prompts.jsonl" ] || [ "$r" = rehearsal ] ||  # the rehearsal can build its own (rehearse.sh)
    die "no runs/$run/manifest/prompts.jsonl: build the prompt manifest first"
  [ "$r" = rehearsal ] || [ -f "$tdir/tokenizer.json" ] || die "no tokenizer in $tdir: set TARGET_MODEL_DIR"
  [ -z "${MACHINE:-}" ] || Q="{\"machine_id\": {\"eq\": $MACHINE}, ${Q#\{}"
  offers=$(vast POST /v0/bundles/ -d "$Q" | jq -c --argjson max "${MAX_DPH:-1e9}" \
    "[.offers[] | select(.verification != \"deverified\" and ($T) and .dph_total <= \$max)] | sort_by(.dph_total) | .[]")
  [ -n "$offers" ] || die "no $r offer fits right now${MAX_DPH:+ at \$$MAX_DPH/h or less} (filters: $Q; $T)"
  offer=$(head -n 1 <<< "$offers")
  jq -r --argjson h "$HOURS" '"offer \(.id): \(.num_gpus) x \(.gpu_name) (\(.gpu_ram / 1000 | floor) GB each), \(.cpu_ram / 1000 | floor) GB RAM, \(.disk_space | floor) GB disk, \(.inet_down | floor)/\(.inet_up | floor) Mbit/s, \(.geolocation // "?")\nprice $\(.dph_total * 1000 | round / 1000)/h, traffic $\(.inet_down_cost * 1000 | round / 1000)/GB in and $\(.inet_up_cost * 1000 | round / 1000)/GB out; the plan has \($h) h of this role: about $\(.dph_total * $h * 100 | round / 100)"' <<< "$offer"
  echo "$(($(wc -l <<< "$offers") - 1)) more offers fit, up to \$$(tail -n 1 <<< "$offers" | jq '.dph_total * 1000 | round / 1000')/h"
  read -r -p "rent it as draft-$run-$r? [y/N] " ok
  [ "$ok" = y ] || die "not rented"
  body=$(jq -cn --arg image "$IMAGE" --arg label "draft-$run-$r" --argjson disk "$DISK" \
    '{client_id: "me", image: $image, disk: $disk, runtype: "ssh_proxy", label: $label, cancel_unavail: true}')
  id=$(vast PUT "/v0/asks/$(jq -r .id <<< "$offer")/" -d "$body" | jq -r '.new_contract // empty')
  [ -n "$id" ] || die "the offer is gone; run rent again"
  record "$run" "$(jq -c --arg r "$r" --argjson id "$id" --argjson t "$(date +%s)" \
    '{event: "rent", t: $t, role: $r, id: $id, offer: .id, gpu: "\(.num_gpus) x \(.gpu_name)", dph: .dph_total, geolocation}' <<< "$offer")"
  vast POST "/v0/instances/$id/ssh/" -d "$(jq -cn --arg k "$(cat "$SK.pub")" '{ssh_key: $k}')" > /dev/null
  echo "rented $id; waiting for it to start (a first pull of the image takes minutes)"
  SECONDS=0
  until info=$(vast GET "/v0/instances/$id/" | jq -c .instances) && st=$(jq -r '.actual_status // ""' <<< "$info") && [ "$st" = running ]; do
    case $st in exited | unknown | offline) die "instance $id is $st: $(jq -r '.status_msg // ""' <<< "$info")" ;; esac
    [ "$SECONDS" -lt 1800 ] || die "instance $id is still ${st:-starting} after 30 min; infra/vast.sh destroy needs a verified run, so remove it in the console"
    sleep 10
  done
  host=$(jq -r .ssh_host <<< "$info") port=$(jq -r .ssh_port <<< "$info")
  ssh_opts "$run"
  until ssh "${SSH_OPTS[@]}" -p "$port" "root@$host" true 2> /dev/null; do sleep 10; [ "$SECONDS" -lt 2400 ] || die "ssh never answered"; done
  local s=(ssh "${SSH_OPTS[@]}" -p "$port" "root@$host")
  COPYFILE_DISABLE=1 tar --no-xattrs -czf - draftkit configs infra tests pyproject.toml uv.lock .python-version versions.env |
    "${s[@]}" 'rm -rf /workspace/draft && mkdir -p /workspace/draft /workspace/run/manifest /workspace/models/target-dir && tar -xzf - -C /workspace/draft'
  # tar, not rsync: the image may have no rsync until the bootstrap installs it for the pulls
  COPYFILE_DISABLE=1 tar --no-xattrs -czf - -C "runs/$run/manifest" . | "${s[@]}" 'tar -xzf - -C /workspace/run/manifest'
  [ "$r" = rehearsal ] || COPYFILE_DISABLE=1 tar --no-xattrs -czf - -C "$tdir" tokenizer.json tokenizer_config.json \
    chat_template.jinja config.json generation_config.json | "${s[@]}" 'tar -xzf - -C /workspace/models/target-dir'
  local envs="ROLE=$r"
  [ "$r" != vllm ] || envs="$envs HF_TOKEN=${HF_TOKEN:?the vllm role needs a read-only HF_TOKEN for the gated FP8 weights}"
  # only the nohup command goes to the background (cd ... && cmd & would hold this ssh open until the bootstrap ends)
  "${s[@]}" "$envs nohup bash /workspace/draft/infra/bootstrap_$([ "$kind" = trainer ] && echo trainer || echo teacher).sh > /workspace/run/bootstrap.log 2>&1 < /dev/null &"
  echo "bootstrap started; follow it with: infra/vast.sh ssh $run $r tail -f /workspace/run/bootstrap.log"
  echo "ssh -p $port root@$host"
}

destroy() {
  local run=${1:-} role=${2:-} id label rest rc=0 found
  [ -n "$run" ] || die "usage: infra/vast.sh destroy <run> [role]"
  [ -f "runs/$run/VERIFIED" ] || { [ -n "$role" ] && [ -f "runs/$run/VERIFIED.$role" ]; } ||
    die "runs/$run/VERIFIED${role:+.$role} missing: infra/collect.sh pull $run, then verify $run${role:+ $role}, first"
  # an unanswered API call must not read as "nothing left to destroy"
  found=$(instances "$run") || die "the vast.ai API did not answer: nothing was destroyed; run destroy again"
  if [ -n "$role" ]; then  # that instance alone, by its whole label
    found=$(awk -F'\t' -v l="draft-$run-$role" '$2 == l' <<< "$found")
    [ -n "$found" ] || die "no instance draft-$run-$role"
  fi
  while IFS=$'\t' read -r id label rest; do
    [ -n "$id" ] || continue
    if vast DELETE "/v0/instances/$id/" | jq -e .success > /dev/null; then
      echo "destroyed $id ($label)"
      record "$run" "$(jq -cn --argjson id "$id" --argjson t "$(date +%s)" '{event: "destroy", t: $t, id: $id}')"
    else
      echo "could not destroy $id ($label)" >&2
      rc=1
    fi
  done <<< "$found"
  echo "left on the account:"
  list
  return $rc
}

stop() {
  local run=${1:-} role=${2:-} id label rest found
  [ -n "$run" ] && [ -n "$role" ] || die "usage: infra/vast.sh stop <run> <role>"
  found=$(instances "$run") || die "the vast.ai API did not answer: nothing was stopped; run stop again"
  found=$(awk -F'\t' -v l="draft-$run-$role" '$2 == l' <<< "$found")
  [ -n "$found" ] || die "no instance draft-$run-$role"
  while IFS=$'\t' read -r id label rest; do
    vast PUT "/v0/instances/$id/" -d '{"state": "stopped"}' | jq -e .success > /dev/null ||
      die "could not stop $id ($label)"
    echo "stopped $id ($label): its disk is kept, and billed, until infra/vast.sh destroy"
    record "$run" "$(jq -cn --argjson id "$id" --argjson t "$(date +%s)" '{event: "stop", t: $t, id: $id}')"
  done <<< "$found"
}

list() { instances "${1:-}" | awk -F'\t' '{printf "%s  %s  %sx %s  $%s/h  %s  ssh -p %s root@%s\n", $1, $2, $4, $3, $5, $6, $8, $7}'; }

hosts() { # the last answer is kept in runs/<run>/hosts: pulls and ssh go on while the API is out of reach
  local run=${1:?usage: infra/vast.sh hosts <run>} out
  if out=$(instances "$run" | awk -F'\t' -v p="draft-$run-" '{print substr($2, length(p) + 1), $7, $8}'); then
    mkdir -p "runs/$run" && printf '%s\n' "$out" > "runs/$run/hosts"
  else
    [ -f "runs/$run/hosts" ] || die "the vast.ai API did not answer, and runs/$run/hosts has no earlier answer"
    echo "the vast.ai API did not answer; using runs/$run/hosts" >&2
    out=$(cat "runs/$run/hosts")
  fi
  [ -z "$out" ] || echo "$out"
}

ssh_to() {
  local run=${1:?usage: infra/vast.sh ssh <run> <role> [command]} r=${2:?role} h
  h=$(hosts "$run" | awk -v r="$r" '$1 == r {print $2, $3; exit}')
  [ -n "$h" ] || die "no instance draft-$run-$r"
  ssh_opts "$run"
  exec ssh "${SSH_OPTS[@]}" -p "${h#* }" "root@${h% *}" "${@:3}"
}

cmd=${1:-}
[ $# -eq 0 ] || shift
case $cmd in rent | list | hosts | ssh | destroy | stop) ;; *) sed -n '2,22p' "$0"; exit 2 ;; esac
command -v jq > /dev/null || die "needs jq (brew install jq)"
KEY=${VAST_API_KEY:-$(cat "${XDG_CONFIG_HOME:-$HOME/.config}/vastai/vast_api_key" 2> /dev/null || true)}
[ -n "$KEY" ] || die "no vast.ai API key: set VAST_API_KEY, or save it once with: vastai set api-key <key>"
SK=${SSH_KEY:-}
[ -n "$SK" ] || for SK in ~/.ssh/id_ed25519 ~/.ssh/id_rsa; do [ ! -f "$SK" ] || break; done
case $cmd in ssh) ssh_to "$@" ;; *) $cmd "$@" ;; esac
