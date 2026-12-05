"""The figures of reports/flash-3/plan.md that are not in reports/flash-2/report.md, from the raw files of run flash-2.

    uv run python reports/flash-3/evidence.py        # writes reports/flash-3/evidence.json, changes nothing under runs/

Reads runs/flash-2/trainer: each replay's tau.csv, three configurations' metrics.jsonl, the train rollouts.
"""
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

RUN = Path("runs/flash-2/trainer")
SIZES = {"1/8": ("mix-lr2e-06-data0.125", 500), "1/4": ("mix-lr2e-06-data0.25", 1000),
         "1/2": ("mix-lr2e-06-data0.5", 2000), "all": ("pilot", 4000)}  # replay of each size, its first train rollouts
OLD = ["aya", "dolly", "gsm8k", "magicoder", "oasst2", "ultrachat"]


def tau(arm):
    """{(split, source, profile, rule, gamma): tokens per pass} of a replay."""
    with open(RUN / "replay" / arm / "tau.csv") as f:
        return {(r["split"], r["source"], r["profile"], r["rule"], int(r["gamma"])): float(r["tau"])
                for r in csv.DictReader(f)}


def gain(a, b, key):
    return round(100 * (a[key] / b[key] - 1), 3)


def primary(a, b, split, source):
    """Mean of greedy text under G and the default sampler under A at 4 drafted tokens: the gate's score, per source."""
    return round((gain(a, b, (split, source, "greedy", "G", 4)) + gain(a, b, (split, source, "mesh-default", "A", 4))) / 2, 3)


def train_rows():
    """(source, profile, written tokens) of every train rollout, in the order the trainer loads them."""
    out = []
    for p in sorted((RUN / "rollouts/train").glob("*.parquet")):
        t = pq.read_table(p, columns=["source", "profile", "gen_ids"])
        off = t.column("gen_ids").combine_chunks().offsets.to_numpy()
        out += [(s, pr, int(off[i + 1] - off[i]))
                for i, (s, pr) in enumerate(zip(t.column("source").to_pylist(), t.column("profile").to_pylist()))]
    return out


def checkpoints(name):
    """Every checkpoint of a configuration on the 800 selection rollouts, against the stock draft (step 0)."""
    with open(next(RUN.glob(f"train*/{name}/metrics.jsonl"))) as f:  # the added rate is in train-below/
        ck = [json.loads(x)["checkpoint"] for x in f if '"checkpoint"' in x]
    s = ck[0]
    return [{"step": c["step"], "primary_pct": round(100 * (c["score"] / s["score"] - 1), 2),
             "c_pct": round(100 * (c["score_c"] / s["score_c"] - 1), 2), "kl_pct": round(100 * (c["kl"] / s["kl"] - 1), 1),
             "tv_pct": round(100 * (c["tv"] / s["tv"] - 1), 1), "agree_pts": round(100 * (c["agree"] - s["agree"]), 2),
             "fixed_pct": round(100 * c["fixed"], 2), "broken_pct": round(100 * c["broken"], 2)} for c in ck[1:]]


def main():
    stock, served, chosen = tau("stock"), tau("lk-served"), tau("pilot")
    rows = train_rows()
    sizes = {k: tau(arm) for k, (arm, _) in SIZES.items()}

    by_source = []  # section 1.3: a source's gain against the tokens of it the draft has seen
    for src in OLD + ["cnn_dailymail", "thinking"]:
        for k, (_, n) in SIZES.items():
            if src == "thinking":
                seen = sum(t for _, pr, t in rows[:n] if pr == "thinking")
                g = {"gain_pct": gain(sizes[k], stock, ("eval", "all", "thinking", "A", 4)),
                     "gain_c_pct": gain(sizes[k], stock, ("eval", "all", "thinking", "C", 4))}
            else:
                seen = sum(t for s, _, t in rows[:n] if s == src)
                g = {"gain_pct": primary(sizes[k], stock, "transfer" if src == "cnn_dailymail" else "eval", src)}
            by_source.append({"source": src, "size": k, "tokens_of_it": seen, **g})

    rules = []  # section 1.4: the rules in tokens per pass
    for split in ("eval", "transfer"):
        for prof in ("mesh-default", "thinking"):
            for g in (4, 8):
                rules.append({"split": split, "profile": prof, "gamma": g,
                              **{f"stock_{r}": stock[(split, "all", prof, r, g)] for r in "ABC"},
                              **{f"served_{r}": served[(split, "all", prof, r, g)] for r in "ABC"},
                              **{f"standard_{r}": chosen[(split, "all", prof, r, g)] for r in "ABC"}})

    by_gamma = [{"profile": p, "rule": r, "gamma": g, "stock": stock[("eval", "all", p, r, g)],
                 "served": served[("eval", "all", p, r, g)], "gain_pct": gain(served, stock, ("eval", "all", p, r, g))}
                for p, r in (("greedy", "G"), ("mesh-default", "A"), ("mesh-default", "C"), ("thinking", "A"), ("thinking", "C"))
                for g in (1, 2, 4, 8, 16)]

    transfer_c = {s: gain(served, stock, (s, "all", "mesh-default", "C", 4)) for s in ("eval", "transfer")}
    out = {"by_source": by_source, "rules": rules, "by_gamma": by_gamma, "served_loss_default_sampler_rule_c": transfer_c,
           "first_pass": {n: checkpoints(n) for n in ("lk-served", "mix-lr2e-06", "mix-lr1e-06")},
           "positions_per_step": 4483.32}
    Path("reports/flash-3/evidence.json").write_text(json.dumps(out, indent=1) + "\n")

    for src in OLD + ["cnn_dailymail", "thinking"]:
        r = [x for x in by_source if x["source"] == src]
        print(f"{src:14s}", "  ".join(f"{x['tokens_of_it'] / 1e3:5.0f}k {x['gain_pct']:+.2f}%" for x in r))
    assert abs(primary(sizes["all"], stock, "eval", "all") - 1.85) < 0.02  # the gate's figure of reports/flash-2/report.md


if __name__ == "__main__":
    main()
