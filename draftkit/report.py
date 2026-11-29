"""reports/<run>/report.md, built from the raw files of runs/<run>/ alone (both machines' pulls, the mesh's
measurements, the manifest)."""
import csv
import json
import time
from pathlib import Path

PRIMARY = [("greedy", "G"), ("mesh-default", "A"), ("mesh-default", "C")]


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return out + ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in rows] + [""]


def read_csv(p):
    return list(csv.DictReader(open(p))) if p.exists() else []


def tau(rows, split, source, profile, rule, g):
    for r in rows:
        if (r["split"], r["source"], r["profile"], r["rule"], r["gamma"]) == (split, source, profile, rule, str(g)):
            return f"{float(r['tau']):.2f} [{float(r['lo']):.2f}, {float(r['hi']):.2f}]"


def cost(manifest):
    """Rented hours times price, from the lines infra/vast.sh writes on rent and destroy."""
    lines = [json.loads(x) for x in open(manifest / "offers.jsonl")] if (manifest / "offers.jsonl").exists() else []
    ends = {x["id"]: x["t"] for x in lines if x.get("event") == "destroy"}
    rows, total = [], 0.0
    for x in (x for x in lines if x.get("event") == "rent"):
        h = (ends.get(x["id"], time.time()) - x["t"]) / 3600
        rows.append([x["role"], x["id"], x["gpu"], f"${x['dph']:.2f}/h", f"{h:.1f} h", f"${h * x['dph']:.2f}"])
        total += h * x["dph"]
    return rows, total


def main(run_dir, out=None):
    run = Path(run_dir)
    out = Path(out or Path("reports") / run.name)
    out.mkdir(parents=True, exist_ok=True)
    every = {p.parent.name: read_csv(p) for p in sorted(run.glob("*/replay/*/tau.csv"))}
    pos_all = {p.parent.name: read_csv(p) for p in sorted(run.glob("*/replay/*/positions.csv"))}
    arms = {a: v for a, v in every.items() if not a.startswith("bench-")}  # bench-<arm>: level 2's prediction only
    pos = {a: v for a, v in pos_all.items() if not a.startswith("bench-")}
    bench = {}
    for p in sorted(run.glob("*/bench/*/done.json")):
        b = json.loads(p.read_text())
        b["requests"] = [json.loads(x) for x in open(p.parent / "requests.jsonl")]
        bench[b["config"]] = b
    proj = json.loads((run / "mesh/project.json").read_text()) if (run / "mesh/project.json").exists() else {}
    md = [f"# Draft against no draft: run {run.name}", "", f"Built {time.strftime('%Y-%m-%d %H:%M')} from {run}.", ""]

    md += ["## Summary", ""]
    rows = [["none", "1", _tps(bench.get("none")), _proj_none(proj)]]
    for arm in arms:
        best = max((c for c in bench if c.startswith(arm + "-n")), default=None,
                   key=lambda c: (bench[c].get("mesh-default") or {}).get("tokens_per_s") or 0)
        rows.append([arm, ", ".join(_t(arms[arm], p, r) for p, r in PRIMARY),
                     _tps(bench.get(best)) + (f" ({best})" if best else ""), _proj(proj, arm)])
    for c in ("mtp", "ngram"):
        if c in bench:
            rows.append([c, "not applicable", _tps(bench[c]), "not applicable"])
    md += table(["", "Tokens per pass, gamma = 4 (G greedy, A, C default)", "llama.cpp tokens/s (greedy, default)",
                 "Projected mesh tokens/s (G, A)"], rows)

    md += ["## Tokens per pass by draft length (eval, 95% intervals)", ""]
    for p, r in PRIMARY:
        md += [f"Profile {p}, rule {r}:", ""]
        md += table(["gamma"] + list(arms), [[g] + [tau(arms[a], "eval", "all", p, r, g) for a in arms]
                                             for g in (1, 2, 3, 4, 5, 6, 8, 12, 16)])

    md += ["## Accepted share by position in the draft (eval, gamma = 4)", ""]
    md += table(["arm", "profile/rule"] + [f"position {j}" for j in range(1, 5)],
                [[a, f"{p}/{r}"] + [next((x["accepted"] for x in pos[a] if (x["split"], x["source"], x["profile"],
                  x["rule"], x["gamma"], x["j"]) == ("eval", "all", p, r, "4", str(j))), None) for j in range(1, 5)]
                 for a in pos for p, r in PRIMARY])

    md += ["## By source and profile (tau(4), rule G on greedy, else A)", ""]
    keys = sorted({(x["split"], x["source"], x["profile"]) for a in arms.values() for x in a if x["source"] != "all"})
    md += table(["split", "source", "profile"] + list(arms),
                [[s, src, p] + [tau(arms[a], s, src, p, "G" if p == "greedy" else "A", 4) for a in arms]
                 for s, src, p in keys])

    md += ["## eval against transfer (tau(4))", ""]
    md += table(["arm", "profile/rule", "eval", "transfer"],
                [[a, f"{p}/{r}", tau(arms[a], "eval", "all", p, r, 4), tau(arms[a], "transfer", "all", p, r, 4)]
                 for a in arms for p, r in PRIMARY])

    for p in sorted(run.glob("*/train/sweep.json")):
        s = json.loads(p.read_text())
        more = [k for k in ("score_c", "kl", "tv", "agree", "fixed", "broken") if k in s["curve"][-1]]  # not flash-1's
        nums = lambda r: [round(r[k], 4) for k in ["score"] + more if k in r]
        md += ["## Sweep and learning curve", "", f"Best: {s['best']}", ""]
        if "stock" in s:  # held-out KL, TVD and top-token agreement on the selection rollouts, then against stock
            md += ["Stock on the same rollouts: " + ", ".join(f"{k} {v:.4f}" for k, v in s["stock"].items()
                                                              if k != "parts") + ".", ""]
        md += table(["run", "loss", "lr", "primary score"] + more,
                    [[n, json.dumps(r["loss"]), r["lr"]] + nums(r)
                     for n, r in {**s["runs"], **s.get("extra", {})}.items()])
        md += table(["share of pilot", "tokens", "primary score"] + more,
                    [[c["fraction"], c["tokens"]] + nums(c) for c in s["curve"]])
        md += [f"Gain per doubling: {[round(g, 4) for g in s['gains_per_doubling']]}; suggested full size: "
               f"{s['suggested_tokens']:.0f} tokens.", ""]

    for p in sorted(run.glob("*/export/check.json")):
        c = json.loads(p.read_text())
        md += ["## Quantisation check", ""]
        md += table(["file", "same top token as bf16 (%)", "mean KLD"],
                    [[q, (c.get(q) or {}).get("same_top_p"), (c.get(q) or {}).get("mean_kld")] for q in ("Q8_0", "Q4_K_M")])
        md += [f"Token table equals the target's: {(c.get('vocab') or {}).get('equal')}. G4 quantisation: "
               f"{c.get('g4_quant')}.", ""]

    if bench:
        md += ["## Level 2: llama.cpp on one machine", "",
               "Accepted share predicted by replay comes from the none configuration's own requests (rollouts/bench).", ""]
        pred = {a[len("bench-"):]: rows for a, rows in pos_all.items() if a.startswith("bench-")}
        none = {r["sample_id"]: r["ids"] for r in (bench.get("none") or {}).get("requests", []) if r["profile"] == "greedy"}
        rows = []
        for c, b in bench.items():
            arm, _, n = c.rpartition("-n")
            mism = [r["ids"] != none[r["sample_id"]] for r in b["requests"] if r["profile"] == "greedy" and r["sample_id"] in none]
            rows.append([c, (b.get("greedy") or {}).get("tokens_per_s"), (b.get("mesh-default") or {}).get("tokens_per_s"),
                         _r(b.get("accepted_share")), _predicted(pred.get(arm), n) if n.isdigit() else None,
                         f"{sum(mism)}/{len(mism)}" if c != "none" and mism else None])
        md += table(["configuration", "tokens/s greedy", "tokens/s default", "accepted share (server)",
                     "predicted by replay (G, A)", "greedy texts unlike none's"], rows)

    if proj:
        md += ["## Level 3: projection onto the ring", "",
               f"No draft: {proj['no_draft']['tokens_per_s']} tokens/s. Draft step {proj['t_draft_ms']} ms, rollback "
               f"{proj['t_rollback_ms']} ms (assumed), the head's output layer {proj.get('head_row_ms')} ms a row. G3 (b): "
               + (f"{proj['g3b_speed']}x, {'passes' if proj['g3b'] else 'fails'}." if "g3b" in proj
                  else "no replay named tuned or pilot yet."), ""]
        md += table(["arm, profile/rule", "best gamma", "tokens per pass", "tokens/s", "against no draft"],
                    [[k, b["gamma"], b["tau"], b["tokens_per_s"], f"{b['speed']}x"] for k, b in proj["best"].items()])

    rows, total = cost(run / "manifest")
    if rows:
        md += ["## What the run cost (rented time, disk and traffic not included)", ""]
        md += table(["role", "instance", "GPU", "price", "rented", "cost"], rows) + [f"Total: ${total:.2f}", ""]
    (out / "report.md").write_text("\n".join(md))
    print(f"wrote {out / 'report.md'}")


def _r(x):
    return None if x is None else round(x, 3)


def _t(rows, p, r):
    for x in rows:
        if (x["split"], x["source"], x["profile"], x["rule"], x["gamma"]) == ("eval", "all", p, r, "4"):
            return f"{float(x['tau']):.2f}"
    return "-"


def _tps(b):
    return "-" if not b else f"{(b.get('greedy') or {}).get('tokens_per_s')}, {(b.get('mesh-default') or {}).get('tokens_per_s')}"


def _proj_none(proj):
    return f"{proj['no_draft']['tokens_per_s']}" if proj else "-"


def _proj(proj, arm):
    best = (proj or {}).get("best", {})
    vals = [best.get(f"{arm} {p}/{r}") for p, r in (("greedy", "G"), ("mesh-default", "A"))]
    return ", ".join(f"{b['tokens_per_s']} (gamma {b['gamma']})" if b else "-" for b in vals)


def _predicted(rows, n):
    """The accepted share replay predicts at gamma = n: the expected accepted per pass over the n drafted."""
    if not rows:
        return None
    out = []
    for p, r in (("greedy", "G"), ("mesh-default", "A")):
        ge = [float(x["share_ge"]) for x in rows if (x["split"], x["source"], x["profile"], x["rule"], x["gamma"]) ==
              ("bench", "all", p, r, n)]
        out.append(f"{sum(ge) / int(n):.3f}" if ge else "-")
    return ", ".join(out)
