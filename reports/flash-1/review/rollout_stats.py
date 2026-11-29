"""what the rollouts look like. Reads runs/flash-1/trainer/rollouts."""
import json, sys
from collections import defaultdict
import numpy as np
from draftkit import shards
R = "runs/flash-1/trainer/rollouts"
out = {}
for split in ("eval", "transfer", "train"):
    rows = shards.load(shards.paths(R, [split]))
    g = defaultdict(lambda: dict(n=0, tok=0, limit=0, prompt=0, dropped=0, skipped=0, kept=0))
    mass40, mass20, p1, ent, ywr = [], [], [], [], []
    for r in rows:
        T, P = len(r["gen_ids"]), len(r["prompt_ids"])
        for key in (("all", "all"), (r["profile"], "all"), ("all", r["source"]), (r["profile"], r["source"])):
            d = g[key]
            d["n"] += 1; d["tok"] += T; d["limit"] += r["stop"] == "limit"; d["prompt"] += P
            keep = min(T, 2048 - P + 1)
            d["kept"] += max(keep, 0); d["dropped"] += T - max(keep, 0); d["skipped"] += keep < 1
        if T:
            p = np.exp(r["top_logp"].astype(np.float64))
            mass40.append(p.sum(1)); mass20.append(p[:, :20].sum(1)); p1.append(p[:, 0])
            tail = np.clip(1 - p.sum(1), 1e-12, None)
            ent.append(-(p * r["top_logp"]).sum(1) - tail * np.log(tail))
            ywr.append(r["gen_ids"] == r["top_ids"][:, 0])
    m40, m20, p1, ent, ywr = map(np.concatenate, (mass40, mass20, p1, ent, ywr))
    print(f"\n=== {split}: {len(rows)} rollouts, {len(m40)} tokens")
    print(f" top-40 mass: mean {m40.mean():.4f}, p1 {np.percentile(m40,1):.4f}, p10 {np.percentile(m40,10):.4f}, min {m40.min():.4f}, share >0.999: {(m40>0.999).mean():.3f}, share ==1(>1-1e-6): {(m40>1-1e-6).mean():.3f}")
    print(f" top-20 mass: mean {m20.mean():.4f}, p1 {np.percentile(m20,1):.4f}, p10 {np.percentile(m20,10):.4f}")
    print(f" teacher top-1 prob: mean {p1.mean():.4f}, median {np.median(p1):.4f}; share p1>0.9: {(p1>0.9).mean():.3f}, >0.99: {(p1>0.99).mean():.3f}, <0.5: {(p1<0.5).mean():.3f}")
    print(f" teacher entropy (top40+tail) mean {ent.mean():.4f} nats; written token == teacher top-1: {ywr.mean():.4f}")
    print(f" {'profile':14} {'source':14} {'n':>5} {'tokens':>8} {'mean':>6} {'limit%':>7} {'prompt':>7} {'dropped%':>8} {'skipped':>7}")
    for (prof, src), d in sorted(g.items()):
        if src == "all" or prof == "all":
            print(f" {prof:14} {src:14} {d['n']:5d} {d['tok']:8d} {d['tok']/d['n']:6.0f} {100*d['limit']/d['n']:7.1f} {d['prompt']/d['n']:7.0f} {100*d['dropped']/max(d['tok'],1):8.2f} {d['skipped']:7d}")
    out[split] = {f"{k[0]}|{k[1]}": v for k, v in g.items()}
    if split == "eval":  # the selection set: first 150 greedy + first 150 mesh-default
        sel = [r for r in rows if r["profile"] == "greedy"][:150] + [r for r in rows if r["profile"] == "mesh-default"][:150]
        from collections import Counter
        print(" selection set sources:", dict(Counter((r["profile"], r["source"]) for r in sel)))
        print(" selection set tokens:", sum(len(r["gen_ids"]) for r in sel))
        print(" eval sources (greedy):", dict(Counter(r["source"] for r in rows if r["profile"] == "greedy")))
json.dump(out, open(sys.argv[1], "w"))
