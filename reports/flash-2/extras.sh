#!/usr/bin/env bash
# flash-2, after infra/pilot.sh trainer. Two things the kit's sweep does not do. Resumes.
# 1. The rate below the sweep's range. The sweep's best rate was its lowest, 2e-6, and the pilot is to end with "the
#    best rate and whether it is inside the sweep" (reports/flash-1/training-review.md, section 5). So the same loss
#    at 1e-6, and at 5e-7 if 1e-6 scored above 2e-6. Through the sweep's own code, on a copy of train.yaml whose sweep
#    is those rates alone, in train-below/: train/ stays what the kit's sweep wrote, and mix there is a link to it, so
#    it is not trained again. Same seed, so the same order of the data as the sweep's four rates.
# 2. The kept checkpoint of every configuration replayed over all eval and transfer rollouts under every rule. The
#    sweep scores them on 800 eval rollouts of two profiles, the ones that chose the checkpoint; replay/pilot is the
#    sweep's best, so that one is skipped here.
set -euo pipefail
cd /workspace/draft
R=/workspace/run B=/workspace/run/train-below
score() { .venv/bin/python -c "import json, sys; print(json.load(open(sys.argv[1]))['best']['score'])" "$1"; }
below() {
  .venv/bin/python - "$@" <<'PY'
import sys, yaml
c = yaml.safe_load(open("configs/train.yaml"))
c["sweep"] = {"losses": ["mix"], "lrs": [float(x) for x in sys.argv[1:]], "curve": []}
yaml.safe_dump(c, open("/workspace/run/train-below/train.yaml", "w"))
PY
  echo "== $(date '+%F %T') draftkit train below the sweep: $*"
  .venv/bin/draftkit train "$B/train.yaml" --sweep pilot --out "$B"
}
mkdir -p "$B"
ln -sfn ../train/mix "$B/mix"
below 1e-6
if .venv/bin/python -c "import sys; sys.exit(not float(sys.argv[1]) > float(sys.argv[2]))" \
    "$(score "$B/mix-lr1e-06/result.json")" "$(score "$R/train/mix-lr2e-06/result.json")"; then
  below 1e-6 5e-7
fi
best=$(.venv/bin/python -c "import json; print(json.load(open('$R/train/sweep.json'))['best']['run'])")
for d in "$R"/train/*/best "$B"/mix-lr*/best; do
  n=$(basename "$(dirname "$d")")
  [ "$n" != "$best" ] || continue
  [ -f "$R/replay/$n/score.json" ] || { echo "== $(date '+%F %T') draftkit replay $n"; .venv/bin/draftkit replay --draft "$d" --out "$R/replay/$n"; }
done
echo "== $(date '+%F %T') extras done"
