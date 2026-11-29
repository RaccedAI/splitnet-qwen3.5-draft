"""Gain of the tuned draft over stock in tokens per pass (gamma 4), per split, profile and rule, with a paired 95%
interval from resampling rollouts; and the ceiling of rules G and A (a draft that proposes the target's own top token)."""
import json, sys
import numpy as np
import pyarrow.parquet as pq
from draftkit import shards, replay
R = "runs/flash-1/trainer"
rows = {r["sample_id"]: r for r in shards.load(shards.paths(f"{R}/rollouts", ["eval", "transfer"]), columns=["sample_id", "split", "profile", "source", "gen_ids", "top_ids"])}
def load(arm):
    return {(x["sample_id"], x["rule"]): np.asarray(x["acc"], np.float64) for x in pq.read_table(f"{R}/replay/{arm}/accept.parquet").to_pylist()}
S, P = load("stock"), load("pilot")
def tp(accs, g=4):
    n = np.array([len(a) for a in accs]); A = np.zeros((len(accs), n.max()))
    for i, a in enumerate(accs): A[i, :len(a)] = a
    Pp, _ = replay.passes(A, n, g)
    return np.maximum(n - 1, 0).astype(float), Pp[:, g - 1]
rng = np.random.default_rng(0)
out = []
for split in ("eval", "transfer"):
    for profile in ("greedy", "mesh-default", "card-instruct", "thinking"):
        for rule in (["G"] if profile == "greedy" else ["A", "B", "C"]):
            ids = [k[0] for k in S if k[1] == rule and rows[k[0]]["split"] == split and rows[k[0]]["profile"] == profile]
            ts, ps = tp([S[(i, rule)] for i in ids]); tt, pt = tp([P[(i, rule)] for i in ids])
            idx = rng.integers(0, len(ids), (2000, len(ids)))
            g = (tt[idx].sum(1) / pt[idx].sum(1)) / (ts[idx].sum(1) / ps[idx].sum(1)) - 1
            d = dict(split=split, profile=profile, rule=rule, rollouts=len(ids), tokens=int(ts.sum()), stock=ts.sum() / ps.sum(), tuned=tt.sum() / pt.sum(),
                     gain=(tt.sum() / pt.sum()) / (ts.sum() / ps.sum()) - 1, lo=float(np.percentile(g, 2.5)), hi=float(np.percentile(g, 97.5)))
            if rule in ("G", "A"):
                to, po = tp([(rows[i]["gen_ids"] == rows[i]["top_ids"][:, 0]).astype(np.float64) for i in ids])
                d["ceiling"] = to.sum() / po.sum()
                d["gap_closed"] = (d["tuned"] - d["stock"]) / (d["ceiling"] - d["stock"])
            out.append(d)
            print(f"{split:8} {profile:14} {rule}  n={len(ids):4d}  stock {d['stock']:.3f}  tuned {d['tuned']:.3f}  gain {d['gain']:+.2%} [{d['lo']:+.2%}, {d['hi']:+.2%}]" + (f"  ceiling {d['ceiling']:.3f}  gap closed {d['gap_closed']:.1%}" if "ceiling" in d else ""))
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
