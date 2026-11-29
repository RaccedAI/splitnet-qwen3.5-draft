"""Level 3: replayed tokens per pass with the mesh's measured pass times, to tokens per second on the ring.

    with a draft:  ms a token = (T_ring(gamma + 1) + gamma * t_draft + t_rollback) / tau(gamma)
    without:       ms a token =  T_ring(1)

T_ring between measured pass sizes is interpolated linearly. It is measured on prompt passes, which skip the head's
output layer and draw; a verification pass needs both for every row. Their cost per row is the decode step less the
prompt pass at -pass 1, added k times, so T_ring(1) is the decode step the mesh runs today. The mesh has no rollback
yet, so t_rollback is a stated parameter. A projection until the mesh can speculate.
"""
import csv
import json
from pathlib import Path

import numpy as np

PRIMARY = [("greedy", "G"), ("mesh-default", "A")]


def taus(path, split="eval"):
    """{(profile, rule): {gamma: tau}} of a replay's tau.csv, every source together."""
    out = {}
    for r in csv.DictReader(open(path)):
        if r["split"] == split and r["source"] == "all":
            out.setdefault((r["profile"], r["rule"]), {})[int(r["gamma"])] = float(r["tau"])
    return out


def project(replay_dir, mesh_dir, rollback_ms=0.0, gmax=9, split="eval", out=None):
    s = json.loads((Path(mesh_dir) / "summary.json").read_text())
    ks = sorted(int(k) for k in s["T_ring_ms"])
    ms_at = [s["T_ring_ms"][str(k)] for k in ks]
    if 1 not in ks or "t_draft_ms" not in s:
        raise SystemExit("the mesh summary needs T_ring(1) (a bridge with -pass 1) and t_draft (--draft-server)")
    decode = s.get("decode_step_ms", {}).get("1")
    head = max(decode - s["T_ring_ms"]["1"], 0.0) if decode else 0.0  # the head's output layer and draw, per row
    ring = lambda rows: float(np.interp(rows, ks, ms_at)) + rows * head
    none = ring(1)
    rows = []
    for arm_dir in sorted(p.parent for p in Path(replay_dir).glob("*/tau.csv")):
        for (profile, rule), t in taus(arm_dir / "tau.csv", split).items():
            for g in range(1, min(gmax, max(t)) + 1):
                ms = (ring(g + 1) + g * s["t_draft_ms"] + rollback_ms) / t[g]
                rows.append({"arm": arm_dir.name, "profile": profile, "rule": rule, "gamma": g, "tau": t[g],
                             "pass_ms": round(ring(g + 1), 3), "ms_per_token": round(ms, 3),
                             "tokens_per_s": round(1000 / ms, 2), "speed": round(none / ms, 3)})
    best = {}
    for r in rows:
        key = f"{r['arm']} {r['profile']}/{r['rule']}"
        if key not in best or r["speed"] > best[key]["speed"]:
            best[key] = r
    res = {"no_draft": {"ms_per_token": none, "tokens_per_s": round(1000 / none, 2)}, "t_draft_ms": s["t_draft_ms"],
           "head_row_ms": round(head, 3), "t_rollback_ms": rollback_ms, "best": best}
    tuned = [best.get(f"{arm} {p}/{r}") for arm in ("tuned", "pilot") for p, r in PRIMARY]
    tuned = [b for b in tuned if b]
    if tuned:  # G3 (b): the tuned draft at its best gamma, averaged over the two primary rules
        res["g3b_speed"] = round(sum(b["speed"] for b in tuned) / len(tuned), 3)
        res["g3b"] = res["g3b_speed"] >= 1.2
    out = Path(out or mesh_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "project.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "project.json").write_text(json.dumps(res, indent=1))
    for key, b in best.items():
        print(f"{key}: best gamma {b['gamma']}, {b['tokens_per_s']} tokens/s, {b['speed']}x no draft")
    if "g3b" in res:
        print(f"G3 (b): {res['g3b_speed']}x {'passes' if res['g3b'] else 'FAILS'} (needs 1.2x)")
    return res
