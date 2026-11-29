"""Which written tokens the stock draft misses most on greedy eval text, and how many the fine-tune fixed."""
import glob, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from draftkit import shards
R = "runs/flash-1/trainer"
tok = Tokenizer.from_file(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/tokenizer.json"))[0])
rows = {r["sample_id"]: r for r in shards.load(shards.paths(f"{R}/rollouts", ["eval"]), columns=["sample_id", "profile", "gen_ids", "top_logp"])}
def load(arm):
    return {(x["sample_id"], x["rule"]): np.asarray(x["acc"]) for x in pq.read_table(f"{R}/replay/{arm}/accept.parquet").to_pylist()}
S, P = load("stock"), load("pilot")
for profile, rule in (("greedy", "G"), ("thinking", "A")):
    ys, s, p, pos, p1 = [], [], [], [], []
    for sid, r in rows.items():
        if r["profile"] != profile or (sid, rule) not in S: continue
        ys.append(r["gen_ids"]); s.append(S[(sid, rule)]); p.append(P[(sid, rule)]); pos.append(np.arange(len(r["gen_ids"]))); p1.append(np.exp(r["top_logp"][:, 0]))
    ys, s, p, pos, p1 = map(np.concatenate, (ys, s, p, pos, p1))
    print(f"\n== {profile}/{rule}: {len(ys)} positions, stock acc {s.mean():.4f}, pilot {p.mean():.4f}")
    # by position in the answer
    for lo, hi in ((0, 1), (1, 8), (8, 64), (64, 256), (256, 1025)):
        m = (pos >= lo) & (pos < hi)
        print(f"   answer positions {lo:>3}-{hi:<4}: share {m.mean():.4f} stock {s[m].mean():.4f} pilot {p[m].mean():.4f}")
    cnt, miss, fixed, broken, conf = Counter(ys.tolist()), Counter(ys[s == 0].tolist()), Counter(ys[(s == 0) & (p == 1)].tolist()), Counter(ys[(s == 1) & (p == 0)].tolist()), {}
    tot_miss = (s == 0).sum()
    print(f"   {'token':>14} {'count':>7} {'stock acc':>9} {'pilot acc':>9} {'share of misses':>15}")
    cum = 0
    for t, m in miss.most_common(28):
        cum += m
        print(f"   {json.dumps(tok.decode([t]), ensure_ascii=False)[:14]:>14} {cnt[t]:7d} {1 - m / cnt[t]:9.3f} {1 - (m - fixed[t] + broken[t]) / cnt[t]:9.3f} {m / tot_miss:15.4f}")
    print(f"   top 28 tokens hold {cum / tot_miss:.3f} of the misses; distinct written tokens {len(cnt)}, tokens holding half the misses: ", end="")
    c2, k = 0, 0
    for t, m in miss.most_common():
        c2 += m; k += 1
        if c2 >= tot_miss / 2: break
    print(k)
