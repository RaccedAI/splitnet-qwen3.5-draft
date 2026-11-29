"""the selection set's score from the saved checkpoints, and how small a difference 300 rollouts can resolve."""
import json, sys
import numpy as np
import pyarrow.parquet as pq
from draftkit import shards, replay
R = "runs/flash-1/trainer"
rows = shards.load(shards.paths(f"{R}/rollouts", ["eval"]), columns=["sample_id", "profile", "source", "gen_ids"])
sel = [r for r in rows if r["profile"] == "greedy"][:150] + [r for r in rows if r["profile"] == "mesh-default"][:150]
def load(arm):
    return {(x["sample_id"], x["rule"]): np.asarray(x["acc"], np.float64) for x in pq.read_table(f"{R}/replay/{arm}/accept.parquet").to_pylist()}
acc = {a: load(a) for a in ("stock", "pilot")}
def PP(arm, rs, rule):
    a = [acc[arm][(r["sample_id"], rule)] for r in rs]
    n = np.array([len(x) for x in a]); A = np.zeros((len(a), n.max()))
    for i, x in enumerate(a): A[i, :len(x)] = x
    P, _ = replay.passes(A, n, 4)
    return np.maximum(n - 1, 0).astype(float), P[:, 3]
def primary(parts):   # mean over the two (profile, rule) parts of sum(tok)/sum(P)
    return np.mean([t.sum() / p.sum() for t, p in parts])
def parts_of(rs, arm):
    return [PP(arm, [r for r in rs if r["profile"] == "greedy"], "G"), PP(arm, [r for r in rs if r["profile"] == "mesh-default"], "A")]
s, p = parts_of(sel, "stock"), parts_of(sel, "pilot")
print(f"selection set (300): stock {primary(s):.4f}, pilot checkpoint as saved (bf16) {primary(p):.4f} -> {primary(p)/primary(s)-1:+.4%}; in training (float32) the log says 2.7823")
print("  parts stock", [round(t.sum()/q.sum(), 4) for t, q in s], "pilot", [round(t.sum()/q.sum(), 4) for t, q in p])
# paired bootstrap of the gain, resampling rollouts within each part, for several selection-set sizes
rng = np.random.default_rng(0)
allr = {"greedy": [r for r in rows if r["profile"] == "greedy"], "mesh-default": [r for r in rows if r["profile"] == "mesh-default"]}
full = {arm: [PP(arm, allr["greedy"], "G"), PP(arm, allr["mesh-default"], "A")] for arm in acc}
print(f"all eval greedy+default (1198): stock {primary(full['stock']):.4f} pilot {primary(full['pilot']):.4f} -> {primary(full['pilot'])/primary(full['stock'])-1:+.4%}")
out = {}
for per in (150, 300, 599):
    gains, absS = [], []
    for _ in range(2000):
        ps, pp = [], []
        for k in range(2):
            n = len(full["stock"][k][0]); idx = rng.choice(n, per, replace=True)   # a fresh set of `per` rollouts per part
            ps.append((full["stock"][k][0][idx], full["stock"][k][1][idx])); pp.append((full["pilot"][k][0][idx], full["pilot"][k][1][idx]))
        gains.append(primary(pp) / primary(ps) - 1); absS.append(primary(ps))
    g = np.array(gains); a = np.array(absS)
    out[per * 2] = {"gain_sd": g.std(), "abs_sd_rel": a.std() / a.mean()}
    print(f" selection set of {per*2}: paired gain {g.mean():+.4%} +- {g.std():.4%} (1 sd); the score itself varies {a.std()/a.mean():.3%} between sets of this size")
json.dump(out, open(sys.argv[1], "w"), indent=1)
