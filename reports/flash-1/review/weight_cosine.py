"""do two runs move the weights in the same direction? Cosine between their deltas from stock; and how far embedding
rows of tokens the training data never showed have moved."""
import json, sys, glob, itertools
from pathlib import Path
import numpy as np, torch
from safetensors import safe_open
from draftkit import shards
R = "runs/flash-1/trainer"
snap = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/model.safetensors-*"))[0]
S = safe_open(snap, "pt")
names = {"pilot": "mix-lr1e-05/ckpt-000120", "d05": "mix-lr1e-05-data0.5/ckpt-000060", "d025": "mix-lr1e-05-data0.25/ckpt-000032",
         "mix2e5": "mix/ckpt-000120", "lr5e5": "mix-lr5e-05/ckpt-000180", "kl": "kl/ckpt-000120", "tv": "tv/ckpt-000180"}
C = {n: safe_open(f"{R}/train/{p}/model.safetensors", "pt") for n, p in names.items()}
pairs = [("pilot", "d05"), ("pilot", "d025"), ("d05", "d025"), ("pilot", "mix2e5"), ("pilot", "lr5e5"), ("mix2e5", "lr5e5"), ("mix2e5", "kl"), ("kl", "tv"), ("pilot", "kl")]
dot = {p: {} for p in pairs}; nrm = {n: {} for n in names}
def acc(group, deltas):
    for n, d in deltas.items(): nrm[n][group] = nrm[n].get(group, 0.0) + float((d.double() ** 2).sum())
    for a, b in pairs: dot[(a, b)][group] = dot[(a, b)].get(group, 0.0) + float((deltas[a].double() * deltas[b].double()).sum())
# token sets of the training data
rows = shards.load(shards.paths(f"{R}/rollouts", ["train"]), columns=["prompt_ids", "gen_ids", "top_ids"])
V = 248320
seen_in = np.zeros(V, bool); seen_top = np.zeros(V, bool)
for r in rows:
    seen_in[r["prompt_ids"]] = True; seen_in[r["gen_ids"]] = True; seen_top[r["top_ids"].ravel()] = True
cls = np.where(seen_in, 0, np.where(seen_top, 1, 2))   # 0 read or written, 1 only among a top 40, 2 never
print("tokens: read or written", int((cls == 0).sum()), "| only in a top 40", int((cls == 1).sum()), "| never", int((cls == 2).sum()))
del rows
emb_stats = {n: {c: [0.0, 0.0, 0, 0] for c in range(3)} for n in names}   # d2, w2, count, unchanged
keys = [k for k in S.keys() if "language_model" in k]
for k in keys:
    short = k.replace("model.language_model.", "")
    if short == "embed_tokens.weight":
        for a in range(0, V, 16384):
            w0 = S.get_slice(k)[a:a + 16384].float()
            ds = {n: C[n].get_slice(k)[a:a + 16384].float() - w0 for n in names}
            acc("embed_tokens", ds)
            c = torch.from_numpy(cls[a:a + 16384])
            for n, d in ds.items():
                for ci in range(3):
                    m = c == ci
                    if m.any():
                        e = emb_stats[n][ci]; e[0] += float((d[m].double() ** 2).sum()); e[1] += float((w0[m].double() ** 2).sum()); e[2] += int(m.sum()) * d.shape[1]; e[3] += int((d[m] == 0).sum())
    else:
        w0 = S.get_tensor(k).float()
        if w0.ndim < 2: continue
        p = short.split(".")
        g = ".".join(p[2:4]) if p[0] == "layers" else short
        layer = int(p[1]) if p[0] == "layers" else -1
        ds = {n: C[n].get_tensor(k).float() - w0 for n in names}
        acc(g, ds); acc("body", ds); acc(f"layers {layer // 6 * 6:02d}-{layer // 6 * 6 + 5:02d}", ds)
print("\ncosine between deltas from stock:")
groups = ["embed_tokens", "body", "mlp.down_proj", "mlp.up_proj", "mlp.gate_proj", "linear_attn.in_proj_qkv", "linear_attn.out_proj", "self_attn.q_proj", "layers 00-05", "layers 06-11", "layers 12-17", "layers 18-23"]
print(f"{'pair':18}" + "".join(f"{g[-14:]:>15}" for g in groups))
out = {"cos": {}, "emb": {}}
for a, b in pairs:
    row = {g: dot[(a, b)][g] / np.sqrt(nrm[a][g] * nrm[b][g]) for g in groups if g in dot[(a, b)]}
    out["cos"][f"{a}~{b}"] = row
    print(f"{a + '~' + b:18}" + "".join(f"{row.get(g, float('nan')):15.3f}" for g in groups))
print("\nembedding rows by what the training data showed of the token (rel change |dW|/|W|, share of weights unchanged):")
for n in names:
    e = emb_stats[n]
    out["emb"][n] = {["seen", "top40_only", "never"][c]: {"rel": float(np.sqrt(e[c][0] / e[c][1])), "unchanged": e[c][3] / e[c][2], "rows": e[c][2] // 1024} for c in range(3)}
    print(f"  {n:8}", {k: (round(v["rel"], 5), round(v["unchanged"], 3), v["rows"]) for k, v in out["emb"][n].items()})
json.dump(out, open(sys.argv[1], "w"), indent=1)
