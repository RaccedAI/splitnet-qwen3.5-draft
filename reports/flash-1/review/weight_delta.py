"""how far each checkpoint moved from the stock weights, by parameter group, and how much of the move bf16 kept."""
import json, sys, glob
from pathlib import Path
import numpy as np, torch
from safetensors import safe_open
from safetensors.torch import load_file
R = "runs/flash-1/trainer/train"
snap = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/model.safetensors*"))
print("stock files:", snap)
f = safe_open(snap[0], "pt")
keys = [k for k in f.keys()]
print("stock keys:", len(keys), "dtypes:", {str(f.get_slice(k).get_dtype()) for k in keys[:400]})
lm = [k for k in keys if "language_model" in k]
print("language_model keys:", len(lm), lm[:3])
stock = {k: f.get_tensor(k) for k in lm}
def group(k):
    k = k.replace("model.language_model.", "")
    if k.startswith("layers."):
        p = k.split(".")
        return ".".join(p[2:4]) if p[2] in ("linear_attn", "self_attn", "mlp") else p[2]
    return k.rsplit(".", 1)[0]
out = {}
for name in sys.argv[2:]:
    ck = load_file(f"{R}/{name}/model.safetensors")
    assert set(ck) == set(stock), (len(set(ck) ^ set(stock)), list(set(ck) ^ set(stock))[:4])
    g = {}
    for k in ck:
        w0, w1 = stock[k].float(), ck[k].float()
        d = w1 - w0
        a = g.setdefault(group(k), dict(n=0, d2=0.0, w2=0.0, same=0, absd=0.0, onstep=0, big=0))
        a["n"] += d.numel(); a["d2"] += float((d.double() ** 2).sum()); a["w2"] += float((w0.double() ** 2).sum())
        a["same"] += int((d == 0).sum()); a["absd"] += float(d.abs().double().sum())
        if w0.ndim >= 2:   # bf16 grid step at each stock weight: 2^(floor(log2|w|) - 7)
            step = torch.exp2(torch.floor(torch.log2(w0.abs().clamp_min(1e-30))) - 7)
            a["onstep"] += int(((d.abs() - step).abs() < 0.26 * step).sum())      # moved exactly one grid step
            a["big"] += int((d.abs() > 1.5 * step).sum())
    tot = dict(n=0, d2=0.0, w2=0.0, same=0, absd=0.0, onstep=0, big=0)
    for a in g.values():
        for k in tot: tot[k] += a[k]
    g["ALL"] = tot
    print(f"\n== {name}")
    print(f"  {'group':28} {'params':>12} {'rms W':>9} {'rms dW':>9} {'|dW|/|W|':>9} {'unchanged':>10} {'one step':>9} {'>1.5 step':>9}")
    for k, a in sorted(g.items(), key=lambda x: -x[1]["n"]):
        if a["n"] < 100000 and k != "ALL": continue
        print(f"  {k:28} {a['n']:12,d} {np.sqrt(a['w2']/a['n']):9.5f} {np.sqrt(a['d2']/a['n']):9.2e} {np.sqrt(a['d2']/a['w2']):9.5f} {a['same']/a['n']:10.4f} {a['onstep']/a['n']:9.4f} {a['big']/a['n']:9.4f}")
    out[name] = {k: {**a, "rel": float(np.sqrt(a["d2"] / a["w2"])), "rms_w": float(np.sqrt(a["w2"] / a["n"])), "rms_d": float(np.sqrt(a["d2"] / a["n"]))} for k, a in g.items()}
json.dump(out, open(sys.argv[1], "w"), indent=1)
