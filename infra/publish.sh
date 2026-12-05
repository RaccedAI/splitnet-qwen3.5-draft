#!/usr/bin/env bash
# The folder that goes to Hugging Face as the draft's model repo: infra/publish.sh [name]
#
# From run flash-3's final export and the weights it was made from. The three GGUFs are copied under the public name
# with general.name and general.description set (the export leaves "Hf"): their tensors and every other key are the
# export's, so the files reports/flash-3 measured are the files that ship. Beside them go the float32 weights with
# their config (use_cache back on: the trainer turns it off), the target's tokenizer files as the export took them,
# MODEL_CARD.md as README.md, and the two licence texts at their pinned revisions. The check at the end stops on a
# file that is not what it should be and on a name that stays here: a run, the mesh, a local path.
#
# Nothing is uploaded. Once the folder has been read (--private makes a repo that only its owner sees):
#   hf upload <namespace>/<name> runs/flash-3/local/publish/<name> . --private --exclude ".DS_Store"
set -euo pipefail
cd "$(dirname "$0")/.."
. ./versions.env
NAME=${1:-Qwen3.8-Flash-Next-Draft-0.8B}
EXPORT=runs/flash-3/local/export/final
WEIGHTS=runs/flash-3/trainer/train/a1-lk/final-ema
OUT=runs/flash-3/local/publish/$NAME
ABOUT="Draft model for speculative decoding with $TARGET_REPO: $DRAFT_REPO fine-tuned on that model's output distributions."
mkdir -p "$OUT"

for q in bf16 Q8_0 Q4_K_M; do  # the large files are made once: delete one to make it again
  f=$OUT/$NAME-${q/bf16/BF16}.gguf
  [ -f "$f" ] || { uv run gguf-new-metadata --force --general-name "$NAME" --general-description "$ABOUT" \
    "$EXPORT/draft-$q.gguf" "$f.part" && mv "$f.part" "$f"; }
done
[ -f "$OUT/model.safetensors" ] || { cp "$WEIGHTS/model.safetensors" "$OUT/model.part" && mv "$OUT/model.part" "$OUT/model.safetensors"; }
cp "$WEIGHTS/generation_config.json" "$EXPORT"/mesh-model/{tokenizer.json,tokenizer_config.json,chat_template.jinja} "$OUT/"
sed 's/"use_cache": false/"use_cache": true/' "$WEIGHTS/config.json" > "$OUT/config.json"
sed "s/Qwen3.8-Flash-Next-Draft-0.8B/$NAME/g" MODEL_CARD.md > "$OUT/README.md"
curl -fsSL "https://huggingface.co/$TARGET_REPO/raw/$TARGET_REV/LICENSE" -o "$OUT/LICENSE"
curl -fsSL "https://huggingface.co/$DRAFT_REPO/raw/$DRAFT_REV/LICENSE" -o "$OUT/LICENSE-Qwen3.5-0.8B"

uv run python - "$EXPORT" "$WEIGHTS" "$OUT" "$NAME" <<'EOF'
import filecmp, hashlib, json, re, struct, sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader

from draftkit import vocab

export, weights, out, name = sys.argv[1:]
out = Path(out)
SET = {"general.name", "general.description"}
# What the Hub holds at the revisions of versions.env: the sha256 of an LFS file, the git blob id of a small one
HUB = {"tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
       "tokenizer_config.json": "35b5ec3afea617e41060511a1e5b49946e0a2a76",
       "chat_template.jinja": "9bd39df8984ba783a0b32cf2ebcd2117136e79ff",
       "LICENSE": "9557a8961782792814714b7488346732c043793d",
       "LICENSE-Qwen3.5-0.8B": "f938136e3adacfd92be087f6e113b5d6d97f678f"}
STAYS = re.compile(r"flash-\d|splitnet|splitmesh|mesh|racced|cyborg|draftkit|rollout|/Users/|/Volumes/|/workspace", re.I)
ggufs = [f"{name}-{q}.gguf" for q in ("BF16", "Q8_0", "Q4_K_M")]
ships = set(ggufs) | set(HUB) | {"README.md", "config.json", "generation_config.json", "model.safetensors"}
assert {p.name for p in out.iterdir()} == ships, f"not the files of the repo: {sorted({p.name for p in out.iterdir()} ^ ships)}"

text = {}  # every string that ships and is not the target's own, by where it is
for f in ggufs:
    a, b = GGUFReader(f"{export}/draft-{f[len(name) + 1:-5].replace('BF16', 'bf16')}.gguf"), GGUFReader(out / f)
    assert len(a.tensors) == len(b.tensors) and all(
        (x.name, x.tensor_type, x.shape.tolist()) == (y.name, y.tensor_type, y.shape.tolist())
        and np.array_equal(x.data, y.data) for x, y in zip(a.tensors, b.tensors)), f"{f}: not the export's tensors"
    ka, kb = ({k: v.contents() for k, v in r.fields.items() if not k.startswith("GGUF.")} for r in (a, b))
    assert kb["general.name"] == name and set(kb) == set(ka) | SET, f"{f}: its keys are not the export's and the two set"
    assert all(ka[k] == kb[k] for k in ka if k not in SET), f"{f}: a key is not the export's"
    assert kb["tokenizer.chat_template"] == (out / "chat_template.jinja").read_text(), f"{f}: not the target's template"
    assert vocab.compare(out, out / f)["equal"], f"{f}: its token table is not tokenizer.json's"
    text.update({f"{f}: {k}": v for k, v in kb.items() if isinstance(v, str) and k != "tokenizer.chat_template"})

for f, want in HUB.items():
    data = (out / f).read_bytes()
    got = hashlib.sha256(data) if len(want) == 64 else hashlib.sha1(b"blob %d\0" % len(data) + data)
    assert got.hexdigest() == want, f"{f} is not the Hub's file at the pinned revision"
assert filecmp.cmp(f"{weights}/model.safetensors", out / "model.safetensors", shallow=False), "not the run's weights"
assert json.loads((out / "config.json").read_text()) == {**json.loads(Path(weights, "config.json").read_text()),
                                                         "use_cache": True}, "config.json: more than use_cache changed"
with open(out / "model.safetensors", "rb") as h:
    text["model.safetensors: header"] = json.dumps(json.loads(h.read(struct.unpack("<Q", h.read(8))[0]))["__metadata__"])
text.update({f: (out / f).read_text() for f in ("README.md", "config.json", "generation_config.json")})
found = {k: sorted({m.group(0) for m in STAYS.finditer(v)}) for k, v in text.items() if STAYS.search(v)}
assert not found, f"names that stay here: {found}"

for p in sorted(out.iterdir()):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    print(f"{h.hexdigest()}  {p.stat().st_size:>13,}  {p.name}")
print(f"{out}: {len(ships)} files, checked")
EOF
