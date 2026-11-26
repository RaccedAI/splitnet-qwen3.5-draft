#!/usr/bin/env bash
# Regenerates tests/data/sample_vectors.json from splitmeshai's own internal/sample, without changing that checkout:
# tests/go/vectors_test.go is laid over the package with go test -overlay.
#   tests/gen_vectors.sh [path to splitmeshai, default ../splitmeshai]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mesh=$(cd "${1:-$here/../../splitmeshai}" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf '{"Replace": {"%s": "%s"}}' "$mesh/internal/sample/zz_draft_vectors_test.go" "$here/go/vectors_test.go" > "$tmp/overlay.json"
mkdir -p "$here/data"
(cd "$mesh" && DRAFT_VECTORS="$here/data/sample_vectors.json" go test -count=1 -overlay "$tmp/overlay.json" \
  -run TestDraftVectors ./internal/sample)
echo "wrote $here/data/sample_vectors.json from $mesh ($(git -C "$mesh" rev-parse --short HEAD))"
