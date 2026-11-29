"""where the draft misses and what the fine-tune changed, from the replays' accept.parquet and the eval rollouts."""
import json, sys
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from draftkit import shards, replay
R = "runs/flash-1/trainer"
rows = {r["sample_id"]: r for r in shards.load(shards.paths(f"{R}/rollouts", ["eval", "transfer"]))}
def load(arm):
    t = pq.read_table(f"{R}/replay/{arm}/accept.parquet").to_pylist()
    return {(x["sample_id"], x["rule"]): np.asarray(x["acc"], np.float64) for x in t}
stock, pilot = load("stock"), load("pilot")
assert stock.keys() == pilot.keys()
print("rollout x rule entries:", len(stock))

BINS = [0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0000001]
def tau(accs, g=4):
    n = np.array([len(a) for a in accs]); A = np.zeros((len(accs), n.max()))
    for i, a in enumerate(accs): A[i, :len(a)] = a
    P, _ = replay.passes(A, n, g)
    return float(np.maximum(n - 1, 0).sum() / P[:, g - 1].sum())

res = {}
for split in ("eval", "transfer"):
    for profile, rule in (("greedy", "G"), ("mesh-default", "A"), ("thinking", "A"), ("card-instruct", "A"),
                          ("mesh-default", "C"), ("thinking", "C"), ("mesh-default", "B")):
        ids = [k[0] for k in stock if k[1] == rule and rows[k[0]]["split"] == split and rows[k[0]]["profile"] == profile]
        if not ids: continue
        s = [stock[(i, rule)] for i in ids]; p = [pilot[(i, rule)] for i in ids]
        # the oracle for G and A: a draft that proposes the teacher's own top token
        o = [(rows[i]["gen_ids"] == rows[i]["top_ids"][:, 0]).astype(np.float64) for i in ids]
        S, Pi, O = map(np.concatenate, (s, p, o))
        p1 = np.concatenate([np.exp(rows[i]["top_logp"][:, 0].astype(np.float64)) for i in ids])
        key = f"{split}/{profile}/{rule}"
        d = res[key] = {"rollouts": len(ids), "positions": int(len(S)), "acc_stock": S.mean(), "acc_pilot": Pi.mean(),
                        "tau4_stock": tau(s), "tau4_pilot": tau(p)}
        line = f"\n== {key}: {len(ids)} rollouts, {len(S)} positions | mean acc stock {S.mean():.4f} pilot {Pi.mean():.4f} | tau4 stock {d['tau4_stock']:.4f} pilot {d['tau4_pilot']:.4f}"
        if rule in ("G", "A"):
            d["acc_oracle"], d["tau4_oracle"] = O.mean(), tau(o)
            d["tau_oracle_by_gamma"] = {g: tau(o, g) for g in (1, 2, 3, 4, 6, 8)}
            d["tau_stock_by_gamma"] = {g: tau(s, g) for g in (1, 2, 3, 4, 6, 8)}
            d["tau_pilot_by_gamma"] = {g: tau(p, g) for g in (1, 2, 3, 4, 6, 8)}
            line += f" | ORACLE (teacher top-1) acc {O.mean():.4f} tau4 {d['tau4_oracle']:.4f}"
            print(line)
            print("   oracle tau by gamma:", {g: round(v, 3) for g, v in d["tau_oracle_by_gamma"].items()})
            # churn: binary acc under G/A
            fixed = ((S == 0) & (Pi == 1)).mean(); broken = ((S == 1) & (Pi == 0)).mean()
            d["fixed"], d["broken"] = fixed, broken
            print(f"   churn: fixed {fixed:.4f}, broken {broken:.4f}, net {fixed-broken:+.4f}; changed/net ratio {(fixed+broken)/max(fixed-broken,1e-9):.1f}")
            # split misses: target wrote its top-1 (learnable) vs not (sampling noise, rule A cannot win)
            learn = O == 1
            print(f"   positions where target wrote its top-1: {learn.mean():.4f}; stock acc there {S[learn].mean():.4f}, pilot {Pi[learn].mean():.4f}")
            print(f"   share of ALL positions: stock misses on learnable {((S==0)&learn).mean():.4f}, pilot {((Pi==0)&learn).mean():.4f}; unwinnable under A (target wrote non-top-1) {(~learn).mean():.4f} [stock acc there {S[~learn].mean() if (~learn).any() else 0:.4f}]")
            bins = []
            print(f"   {'teacher p1 bin':>16} {'share':>7} {'stock':>7} {'pilot':>7} {'oracle':>7} {'fixed':>7} {'broken':>7} {'miss share(stock)':>18}")
            tot_miss = (S == 0).sum()
            for lo, hi in zip(BINS, BINS[1:]):
                m = (p1 >= lo) & (p1 < hi)
                if not m.any(): continue
                b = dict(lo=lo, hi=min(hi, 1.0), share=m.mean(), stock=S[m].mean(), pilot=Pi[m].mean(), oracle=O[m].mean(),
                         fixed=((S == 0) & (Pi == 1))[m].mean(), broken=((S == 1) & (Pi == 0))[m].mean(),
                         miss_share=((S == 0) & m).sum() / tot_miss)
                bins.append(b)
                print(f"   {lo:7.2f}-{min(hi,1):<7.2f} {b['share']:7.4f} {b['stock']:7.4f} {b['pilot']:7.4f} {b['oracle']:7.4f} {b['fixed']:7.4f} {b['broken']:7.4f} {b['miss_share']:18.4f}")
            d["bins"] = bins
        else:
            print(line)
json.dump(res, open(sys.argv[1], "w"), indent=1, default=float)
