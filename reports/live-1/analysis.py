"""Run live-1: Flash-Next in a stock llama-server with and without a draft, on one rented machine. Every figure the
model card takes from it, from the files the run brought home:
    LLAMA_CPP=/Volumes/PortableSSD/draft-runs/llama.cpp uv run python reports/live-1/analysis.py [bench dir ...]
With no directory it reads runs/live-1/live/bench* and writes reports/live-1/data.json; it prints the tables.

Per configuration and profile, from each request's timings: tokens/s and its ratio to no draft, the share of drafted
tokens the server accepted, tokens per pass of the target (draftkit.bench.summarize), and the greedy replies whose
ids are not the no-draft run's. A configuration the clock stopped counts with the requests it finished.

For the published draft, replay's side on the very replies the server wrote: the same file, run by llama.cpp here
(replay.gguf_topk), says at every token whether the draft's top token is the one written. From that, tau: tokens per
pass when a pass keeps the accepted tokens and one of its own (replay.passes, the card's figure). And the server's
own loop (server_loop), which gives the drafted and accepted counts its timings should show.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
from draftkit import bench, prompts, replay  # noqa: E402
from draftkit.render import Renderer  # noqa: E402

PROFILES = ["greedy", "mesh-default", "thinking", "card-instruct"]
PUBLISHED = ROOT / "runs/flash-3/local/publish/Qwen3.8-Flash-Next-Draft-0.8B/Qwen3.8-Flash-Next-Draft-0.8B-Q4_K_M.gguf"
MANIFEST = ROOT / "runs/live-1/manifest/prompts.jsonl"
MODEL_DIR = ROOT.parent / "splitmeshai/models/Qwen3.8-Flash-Next-Q4_K_M"


def server_loop(acc, g, cap, p=None, pmin=0):
    """(drafted, accepted) as llama-server b12675 counts them over a reply, given for each of its tokens whether the
    draft would have proposed it (acc). The prompt's pass writes token 0. Then a draft of g tokens, or of what the
    request's cap leaves less one (get_n_draft_max). All accepted: the pass that checked them writes the next token
    too. Otherwise the target's token replaces the first wrong one, and for a hybrid target the server restores
    its checkpoint and decodes the accepted tokens again, which writes one more token.
    With --spec-draft-p-min a draft ends before its first token that the draft gives less than pmin (p: its
    probability for its top token at every token of the reply, among its top 10 as its sampler has them). p is
    read along the reply as written, so past a draft's first wrong token it is not what the server saw: that
    moves the drafted count, not the accepted one. A draft with no token is a pass without one."""
    n, k, drafted, accepted = len(acc), 0, 0, 0  # tokens 0..k are written
    while k < n - 1:
        m = min(g, cap - k - 2)
        if pmin:
            j = 0
            while j < m and k + 1 + j < n and p[k + 1 + j] >= pmin:
                j += 1
            m = j
        if m <= 0:
            k += 1
            continue
        a = 0
        while a < m and k + 1 + a < n and acc[k + 1 + a]:
            a += 1
        drafted, accepted = drafted + m, accepted + a
        k += a + 1 if a == m else a + 2
    return drafted, accepted


def replayed(recs, g, cap, pmin=0):
    """Per profile: tau(g) and the server loop's drafted and accepted, the published draft over these replies. With
    a threshold on the draft there is no tau: its drafts are not g tokens long."""
    lines = {x["sample_id"]: x for x in prompts.load(MANIFEST)}
    ren = Renderer(MODEL_DIR)
    rows = [{"prompt_ids": ren.ids(*(lines[r["sample_id"]][k] for k in ("messages", "thinking", "effort"))),
             "gen_ids": r["ids"]} for r in recs]
    tops = replay.gguf_topk(PUBLISHED, rows, 10)
    acc = [top[:, 0] == np.asarray(row["gen_ids"]) for row, (top, _) in zip(rows, tops)]
    prob = [np.exp(lg[:, 0] - np.logaddexp.reduce(lg.astype(np.float64), axis=1)) for _, lg in tops]
    out = {}
    for prof in PROFILES + ["all"]:
        a = [x for x, r in zip(acc, recs) if prof in (r["profile"], "all")]
        q = [x for x, r in zip(prob, recs) if prof in (r["profile"], "all")]
        if not a:
            continue
        n = np.array([len(x) for x in a])
        A = np.zeros((len(a), n.max()))
        for i, x in enumerate(a):
            A[i, :len(x)] = x
        loops = [server_loop(x, g, cap, y, pmin) for x, y in zip(a, q)]
        d, ok = sum(x[0] for x in loops), sum(x[1] for x in loops)
        out[prof] = {"tau": None if pmin else round(float((n - 1).sum() / replay.passes(A, n, g)[0][:, g - 1].sum()), 4),
                     "drafted": d, "accepted": ok, "accepted_share": round(ok / d, 4)}
    return out


def gain(a, b, reps=2000):
    """Tokens/s of the requests a over that of the same requests in b, with a 95% interval from resampling them."""
    b = {r["sample_id"]: r["timings"] for r in b if r["timings"]}
    x = np.array([[r["timings"]["predicted_n"] - 1, r["timings"]["predicted_ms"], b[r["sample_id"]]["predicted_n"] - 1,
                   b[r["sample_id"]]["predicted_ms"]] for r in a if r["sample_id"] in b], dtype=float)
    ratio = lambda s: s[..., 0] / s[..., 1] / (s[..., 2] / s[..., 3])
    boot = ratio(x[np.random.default_rng(0).integers(0, len(x), (reps, len(x)))].sum(1))
    return [round(float(v), 4) for v in (ratio(x.sum(0)), *np.percentile(boot, [2.5, 97.5]))]


def read(d):
    """{configuration: its figures by profile} of one bench directory."""
    recs = {p.parent.name: [json.loads(x) for x in open(p)] for p in sorted(d.glob("*/requests.jsonl"))}
    cap = max(len(r["ids"]) for rs in recs.values() for r in rs)  # the requests' n_predict: the longest reply's length
    none = {r["sample_id"]: r for r in recs.get("none", [])}
    out = {}
    for name, rs in recs.items():
        rs = [r for r in rs if r["timings"]]
        # the stock draft under the same flags (draft-n8-p90: stock-n8-p90), else the one of live-1
        stock = "stock" + name[5:] if name.startswith("draft-") and "stock" + name[5:] in recs else "stock-n4"
        of = lambda p, rows=rs: [r for r in rows if p in (r["profile"], "all")]
        s = {**bench.summarize(name, [], rs, {}), **bench.summarize(name, [], [{**r, "profile": "all"} for r in rs], {})}
        out[name] = c = {p: s[p] for p in PROFILES + ["all"] if p in s}
        for p, v in c.items():
            v["drafted"] = sum(r["timings"].get("draft_n", 0) for r in of(p))
            v["accepted"] = sum(r["timings"].get("draft_n_accepted", 0) for r in of(p))
            for other in ("none", stock):  # on the same requests, which matters for a configuration cut short
                if name not in ("none", other) and other in recs:
                    v["over_" + other.partition("-")[0]] = gain(of(p), recs[other])
        c["complete"] = (d / name / "done.json").exists()
        greedy = [r for r in rs if r["profile"] == "greedy" and r["sample_id"] in none]
        c["greedy_unlike_none"] = [sum(r["ids"] != none[r["sample_id"]]["ids"] for r in greedy), len(greedy)]
        m = re.fullmatch(r"draft-n(\d+)(?:-p(\d+))?", name)
        if m:
            c["replay"] = replayed(rs, int(m[1]), cap, int(m[2] or 0) / 100)
    return out


def main(dirs):
    data = {d.name: read(d) for d in dirs}
    for b, configs in data.items():
        print(f"\n## {b}\n")
        print("| configuration | " + " | ".join(PROFILES + ["all"]) + " | greedy replies unlike no draft's |")
        print("|---|" + "---|" * (len(PROFILES) + 2))
        for name, c in configs.items():
            cells = [f"{c[p]['tokens_per_s']} tok/s" + (f" (x{c[p]['over_none'][0]:.3f})" if "over_none" in c[p] else "")
                     + (f", {100 * c[p]['accepted_share']:.1f}% accepted, {c[p]['tokens_per_pass']} per pass"
                        if c[p].get("accepted_share") is not None else "") if p in c else "" for p in PROFILES + ["all"]]
            print(f"| {name}{'' if c['complete'] else ' (cut short)'} | " + " | ".join(cells)
                  + " | {}/{} |".format(*c["greedy_unlike_none"]))
        for name, c in configs.items():
            for other in ("none", "stock"):
                if f"over_{other}" in c["all"]:
                    print(f"\n{name} over {other}, tokens/s (95% interval): " + "; ".join(
                        "{} {:+.1f}% ({:+.1f} to {:+.1f})".format(p, *(100 * (v - 1) for v in c[p][f"over_{other}"]))
                        for p in PROFILES + ["all"] if p in c))
        for name, c in configs.items():
            if "replay" in c:
                print(f"\n{name}, the server's counts against replay of the same replies (drafted, accepted, share; tau):\n")
                for p, r in c["replay"].items():
                    print(f"- {p}: server {c[p]['drafted']}, {c[p]['accepted']}, {100 * c[p]['accepted_share']:.2f}%; "
                          f"replay {r['drafted']}, {r['accepted']}, {100 * r['accepted_share']:.2f}%"
                          + (f"; tau {r['tau']}" if r["tau"] else ""))
    return data


if __name__ == "__main__":
    given = [Path(x) for x in sys.argv[1:]]
    data = main(given or sorted(p for p in (ROOT / "runs/live-1/live").glob("bench*") if p.is_dir()))
    if not given:
        (Path(__file__).parent / "data.json").write_text(json.dumps(data, indent=1) + "\n")
