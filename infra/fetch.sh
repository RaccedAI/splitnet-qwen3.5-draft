#!/usr/bin/env bash
# Large files of a Hugging Face repo, in ranges over many connections, each checked against the repo's sha256:
#   infra/fetch.sh <repo> <revision> <dir> <path>...
# The bootstrap downloads the GGUFs with it since flash-1, whose teacher had a link that stalls single connections
# (2.5 MB/s on one, 72 MB/s on 128): hf download hung there at 57 of 119 GB. A range under 100 kB/s for 8 s is taken
# again. Rerun to resume: ranges end on PART boundaries (default 32 MiB) and are appended in order, and a file gets
# its name only once its sum is the repo's. N is the connections (default 128).
set -euo pipefail
repo=${1:?usage: infra/fetch.sh <repo> <revision> <dir> <path>...} rev=${2:?revision} dir=${3:?dir}
shift 3
S=${PART:-$((32 << 20))} P=$dir/.parts
mkdir -p "$P"
sha() { if command -v sha256sum > /dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
bytes() { wc -c < "$1" | tr -d ' '; }

part() { # url name first last: one range into $P, again until it is whole
  local out=$P/$2.$3 n=$(($4 - $3 + 1))
  [ ! -f "$out.done" ] || return 0
  until curl -sfL --connect-timeout 10 --speed-limit 100000 --speed-time 8 --max-filesize "$n" -r "$3-$4" -o "$out" "$1" &&
    [ "$(wc -c < "$out")" -eq "$n" ]; do sleep $((RANDOM % 4 + 1)); done
  mv "$out" "$out.done"
}
export -f part
export P

: > "$P/list"
: > "$P/files"
for path in "$@"; do
  [ ! -f "$dir/$path" ] || continue
  url=https://huggingface.co/$repo/resolve/$rev/$path name=${path//\//_}
  # the redirect's headers, as huggingface_hub reads them: the size, and for an LFS file its sha256
  read -r size sum < <(curl -fsSI --retry 5 "$url" | tr -d '\r"' |
    awk 'tolower($1) == "x-linked-size:" {s = $2} tolower($1) == "x-linked-etag:" {e = $2} END {print s, e}')
  [[ $size =~ ^[0-9]+$ && $sum =~ ^[0-9a-f]{64}$ ]] || { echo "$path: no size and sha256 from $url (not an LFS file?)" >&2; exit 1; }
  [ -f "$P/$name.pre" ] || : > "$P/$name.pre"
  for ((a = $(bytes "$P/$name.pre"); a < size; a = b + 1)); do
    b=$(((a / S + 1) * S - 1))
    [ "$b" -lt "$size" ] || b=$((size - 1))
    echo "$url $name $a $b" >> "$P/list"
  done
  echo "$path $name $size $sum" >> "$P/files"
done
echo "$(date '+%T') $(grep -c . "$P/list" || true) ranges of $(grep -c . "$P/files" || true) files over ${N:-128} connections"
xargs -r -P "${N:-128}" -n 4 bash -c 'part "$@"' _ < "$P/list"

while read -r path name size sum; do
  while a=$(bytes "$P/$name.pre") && [ "$a" -lt "$size" ]; do
    cat "$P/$name.$a.done" >> "$P/$name.pre"
    rm "$P/$name.$a.done"
  done
  [ "$(sha "$P/$name.pre" | cut -d' ' -f1)" = "$sum" ] ||
    { echo "$path: its sha256 is not the repo's $sum; it stays in $P/$name.pre" >&2; exit 1; }
  mkdir -p "$(dirname "$dir/$path")"
  mv "$P/$name.pre" "$dir/$path"
  echo "$(date '+%T') ok $path"
done < "$P/files"
rm -r "$P"
