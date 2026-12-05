"""The numbers of run flash-3, from its replays:
    uv run python reports/flash-3/analysis.py        # writes reports/flash-3/data.json and prints its tables

A replay is a directory with accept.parquet (draftkit replay): per rollout and rule, the acceptance at every position.
Gains are of tokens per pass at 4 drafted tokens, tau(4), a draft against the stock draft on the same rollouts, with a
95% interval from resampling rollouts (both drafts on the same resample). The primary score averages rule G on greedy
text and rule A at the mesh's default sampler. Under rule C each draft draws at its own best temperature: the ratio
of the rollout's temperature (0, which is rule A, to 1) that gives it the most on the selecting rollouts, and the
figure is read on the others. The selecting rollouts are those training reads at a checkpoint (draftkit.train.main):
of the new eval the prompts train.selecting names, of flash-1's eval the first 400 greedy and 400 mesh-default.

Three parts: the baselines of plan section 5.2 on the new held-out sets, replayed on this Mac
(runs/flash-3/local/replay); the GGUF files of the stock draft, of flash-2's lk-served checkpoint and of the final
weights through llama.cpp (plan, section 6); and the arms, from the replays the trainers made of each arm's last step
and averaged weights (runs/flash-3/trainer*/replay), each against the stock draft replayed on a trainer.
"""
import json
import sys
import time
from functools import reduce
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from draftkit import project, replay, train

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/flash-3")
OUT = Path(__file__).parent
BOOT = 2000
RATIOS = ["A", *replay.C_AT, "C"]  # the draft's temperature as a share of the rollout's: 0, 0.3 to 0.8, 1
PRIMARY = (("greedy", "G"), ("mesh-default", "A"))
SAMPLED = ("mesh-default", "thinking", "card-instruct")
OLD_SIX = ("ultrachat", "oasst2", "dolly", "magicoder", "gsm8k", "aya")
FILES = ("float32", "bf16", "Q8_0", "Q4_K_M", "Q4_K_M-imat", "Q4_K_M-mix", "bartowski")  # replays <draft>-<file>-<sets>, section 6
# what is read against what (plan, 5.2 and 7): a short name, what it says, and two of the trainers' replays
PAIRS = {"breadth": ("All 24 kinds over the old six, at equal tokens", "a7-old6-ema", "a8-all24-ema"),
         "depth": ("Every token over T of them, all 24 kinds", "a8-all24-ema", "a1-lk-ema"),
         "mix": ("The standard loss over lk-served", "a1-lk-ema", "a2-mix-ema"),
         "lr1e-6": ("1e-6 over 2e-6", "a1-lk-ema", "a3-lk-lr1e-6-ema"),
         "lr4e-6": ("4e-6 over 2e-6", "a1-lk-ema", "a4-lk-lr4e-6-ema"),
         "tvdce": ("tvd-ce on half the tokens over lk-served on all", "a1-lk-ema", "a5-tvdce-ema"),
         "nothink": ("Without thinking text over with it", "a8-all24-ema", "a6-nothink-ema"),
         "ema": ("The averaged weights over the last step's", "a1-lk-last", "a1-lk-ema"),
         "2b": ("The stock 2B over the stock 0.8B", "stock", "stock2b")}
NAMES = {"a1-lk": "Arm 1: lk-served at 2e-6, every token", "a2-mix": "Arm 2: the mix at 2e-6, every token",
         "a3-lk-lr1e-6": "Arm 3: lk-served at 1e-6, every token", "a4-lk-lr4e-6": "Arm 4: lk-served at 4e-6, every token",
         "a5-tvdce": "Arm 5: tvd-ce at 2e-6, half the tokens", "a6-nothink": "Arm 6: no thinking text, T tokens",
         "a7-old6": "Arm 7: the six old kinds, T tokens", "a8-all24": "Arm 8: all 24 kinds, T tokens"}
READINGS = {"test": ("new", "test", "New test set"), "held": ("new", "held", "New test and eval together"),
            "new_eval": ("new", "eval_checking", "New eval, checking half"),
            "new_transfer": ("new", "transfer", "New transfer set"),
            "old_eval": ("old", "eval_checking", "Flash-1's eval, checking half"),
            "old_transfer": ("old", "transfer", "Flash-1's transfer set")}
MB = {"bf16": 1517, "Q8_0": 812, "Q4_K_M": 535, "Q4_K_M-imat": 535, "Q4_K_M-mix": 568, "bartowski": 580}


def read(d):
    """A replay as ({rule: {sample_id: (tokens a draft can win, expected passes at gamma 4)}},
    {sample_id: (split, source, profile)})."""
    rows = pq.read_table(Path(d) / "accept.parquet").to_pylist()
    out = {}
    for rule in sorted({x["rule"] for x in rows}):
        xs = [x for x in rows if x["rule"] == rule]
        acc = [np.asarray(x["acc"], np.float64) for x in xs]
        n = np.array([len(a) for a in acc])
        A = np.zeros((len(acc), n.max()))
        for i, a in enumerate(acc):
            A[i, :len(a)] = a
        P = replay.passes(A, n, 4)[0][:, 3]
        out[rule] = {x["sample_id"]: (max(len(a) - 1, 0), p) for x, a, p in zip(xs, acc, P)}
    return out, {x["sample_id"]: (x["split"], x["source"], x["profile"]) for x in rows}


def tau(D, ids, rule, idx=None):
    t, p = (np.array([D[rule][i][j] for i in ids], float) for j in (0, 1))
    return t.sum() / p.sum() if idx is None else t[idx].sum(1) / p[idx].sum(1)


def gain(S, T, parts, seed=0):
    """tau(4) of T against S over parts [(ids, S's rule, T's rule)], averaged over the parts as the primary score is,
    with a paired 95% interval from resampling rollouts within each part."""
    parts = [p for p in parts if p[0]]
    if not parts:
        return None
    rng = np.random.default_rng(seed)
    s = np.mean([tau(S, ids, rs) for ids, rs, _ in parts])
    t = np.mean([tau(T, ids, rt) for ids, _, rt in parts])
    bs, bt = [], []
    for ids, rs, rt in parts:
        idx = rng.integers(0, len(ids), (BOOT, len(ids)))
        bs.append(tau(S, ids, rs, idx))
        bt.append(tau(T, ids, rt, idx))
    g = np.mean(bt, 0) / np.mean(bs, 0) - 1
    return {"rollouts": int(sum(len(p[0]) for p in parts)), "stock": round(float(s), 4), "tuned": round(float(t), 4),
            "gain_pct": round(100 * (t / s - 1), 3), "lo_pct": round(100 * np.percentile(g, 2.5), 3),
            "hi_pct": round(100 * np.percentile(g, 97.5), 3)}


def best_ratio(D, ids):
    """The rule of RATIOS under which a draft has the most tokens per pass on these rollouts (of those its replay
    has: flash-2's replays were made before the draft had a temperature of its own)."""
    return max((r for r in RATIOS if r in D), key=lambda r: tau(D, ids, r)) if ids else "A"


def temperature(rule):
    return {"A": 0.0, "C": 1.0}.get(rule) if rule in "AC" else float(rule.partition("@")[2])


def versus(S, T, meta, selecting, splits, picks=None):
    """T against S on the rollouts of splits that chose nothing: the primary score, each profile under G or A, each
    sampled profile under rule C with either draft at its best temperature (found on the selecting rollouts), and
    the primary score by source. picks, {profile: (S's rule, T's rule)}, gives the temperatures of a profile that has
    no selecting rollouts here: flash-1's selection rollouts are greedy and mesh-default text only, so thinking text
    on its sets is read at the temperatures chosen on the new eval's selecting half."""
    ids = lambda **kw: [i for i, (split, source, profile) in meta.items() if split in splits and i not in selecting
                        and all({"source": source, "profile": profile}[k] == v for k, v in kw.items())]
    pick = lambda D, p: best_ratio(D, [i for i in selecting if meta[i][2] == p and i in D["A"]])
    out = {"primary": gain(S, T, [(ids(profile=p), r, r) for p, r in PRIMARY]), "profiles": {}, "rule_c": {}, "sources": {}}
    for p in ("greedy", *SAMPLED):
        r = "G" if p == "greedy" else "A"
        out["profiles"][p] = gain(S, T, [(ids(profile=p), r, r)])
    for p in SAMPLED:
        own = any(meta[i][2] == p for i in selecting)
        rs, rt = (pick(S, p), pick(T, p)) if own or not picks or p not in picks else picks[p]
        g = gain(S, T, [(ids(profile=p), rs, rt)])
        if g:
            # what the rule alone gives the stock draft, and rule and training together, against today's mesh
            a = tau(S, ids(profile=p), "A")
            out["rule_c"][p] = {**g, "stock_at": temperature(rs), "tuned_at": temperature(rt), "rules": [rs, rt],
                                "rule_alone_pct": round(100 * (g["stock"] / a - 1), 3),
                                "together_pct": round(100 * (g["tuned"] / a - 1), 3)}
    for s in sorted({v[1] for v in meta.values()}):
        g = gain(S, T, [(ids(source=s, profile=p), r, r) for p, r in PRIMARY])
        if g:
            out["sources"][s] = g
    return out


def new_selecting(meta):
    return {i for i, (split, _, _) in meta.items() if split == "eval" and train.selecting({"sample_id": i})}


def old_selecting(meta):
    """The rollouts flash-2 chose on and every checkpoint of flash-3 reads: the first 400 greedy and the first 400
    mesh-default of flash-1's eval, in shard order (which accept.parquet keeps)."""
    out = set()
    for p in ("greedy", "mesh-default"):
        out |= set([i for i, (split, _, profile) in meta.items() if split == "eval" and profile == p][:400])
    return out


# held: test and the checking half of eval together, for figures by kind of text (a kind has 16 to 44 test rollouts)
SETS = {"new": (new_selecting, {"test": ("test",), "eval_checking": ("eval",), "transfer": ("transfer",),
                                "held": ("test", "eval")}),
        "old": (old_selecting, {"eval_checking": ("eval",), "transfer": ("transfer",)})}


def trainer(path):
    """Where a trainer left a finished replay (replay/<name>/score.json) or arm (train/<arm>/result.json), whichever
    trainer made it; None until it is home."""
    return next((f.parent for f in sorted(RUN.glob(f"trainer*/{path}"))), None)


def arms(L):
    """The arms: each one's last step and averaged weights against the stock draft, all replayed on the trainers, on
    the sets that chose nothing; the pairs of PAIRS, one draft against the other; arm 1's checkpoints, which are the
    learning curve; the arm that would ship, chosen on the selecting rollouts; and the trainer's stock replay against
    this Mac's."""
    R, meta, sel = {}, {}, {}
    for sets, (selecting, _) in SETS.items():
        R["stock", sets], meta[sets] = read(trainer(f"replay/stock-{sets}/score.json"))
        sel[sets] = selecting(meta[sets])

    def rep(name, sets):  # a trainer's replay, read once
        if (name, sets) not in R:
            d = trainer(f"replay/{name}-{sets}/score.json")
            R[name, sets] = read(d)[0] if d else None
        return R[name, sets]

    def against(base, name):  # name against base, on every set both have been replayed on; the new sets first
        out, picks = {}, None
        for sets, (_, splits) in SETS.items():
            if rep(base, sets) and rep(name, sets):
                out[sets] = {k: versus(rep(base, sets), rep(name, sets), meta[sets], sel[sets], split, picks)
                             for k, split in splits.items()}
                if sets == "new":
                    picks = {p: c["rules"] for p, c in out["new"]["test"]["rule_c"].items()}
        return out

    cfg = yaml.safe_load(Path("configs/train.flash3.yaml").read_text())["arms"]
    out = {"arms": {}, "pairs": {}, "curve": []}
    for a, c in cfg.items():
        d = trainer(f"train/{a}/result.json")
        if not d:
            continue
        res = json.loads((d / "result.json").read_text())
        on = lambda sets: {n: {"gain_pct": round(100 * (v["score"] / res["stock"][n]["score"] - 1), 3),
                               "gain_c_pct": round(100 * (v["score_c"] / res["stock"][n]["score_c"] - 1), 3)}
                           for n, v in sets.items()}
        out["arms"][a] = {"trainer": d.parts[-3], "loss": c["loss"], "lr": c["lr"], "rollouts": res["rollouts"],
                          "tokens": res["tokens"], "steps": res["steps"],
                          # the selection rollouts, as training scored them: what an arm may be chosen on
                          "selecting": {w: on(sets) for w, sets in res["final"].items()},
                          "checkpoints": [{"step": k["step"], "weights": k["weights"], **on(k["sets"])}
                                          for k in res["checkpoints"]],
                          "ema": against("stock", f"{a}-ema"), "last": against("stock", f"{a}-last")}
    # what would ship: the best of arms 1 to 5 on the selection rollouts (old and new, averaged), its averaged weights
    pick = lambda a: np.mean([out["arms"][a]["selecting"]["ema"][n]["gain_pct"] for n in ("old", "new")])
    cand = [a for a in list(cfg)[:5] if a in out["arms"]]
    pairs = dict(PAIRS)
    if cand:
        out["final"] = {"arm": max(cand, key=pick), "selecting_pct": {a: round(float(pick(a)), 3) for a in cand}}
        # flash-2's lk-served checkpoint was replayed on this Mac, which agrees with the trainers (trainer_vs_mac)
        for sets, d in (("new", "lk-served-new"), ("old", "lk-served-f32-old")):
            R["flash2", sets] = read(L / d)[0] if (L / d / "accept.parquet").exists() else None
        pairs["flash2"] = ("The final draft over flash-2's lk-served checkpoint", "flash2", out["final"]["arm"] + "-ema")
    out["pairs"] = {k: {"title": title, "base": b, "draft": t, **against(b, t)} for k, (title, b, t) in pairs.items()}

    # flash-2's four sizes of flash-1's data (the mix at 2e-6, 952 steps each), on the old sets as read here
    F2 = Path("runs/flash-2/trainer/replay")
    if (F2 / "stock/accept.parquet").exists():
        S2, m2 = read(F2 / "stock")
        s2 = old_selecting(m2)
        out["flash2_sizes"] = [
            {"tokens": n, **{k: versus(S2, read(F2 / d)[0], m2, s2, split)["primary"] for k, split in SETS["old"][1].items()}}
            for d, n in (("mix-lr2e-06-data0.125", 280107), ("mix-lr2e-06-data0.25", 554446),
                         ("mix-lr2e-06-data0.5", 1068445), ("pilot", 2139524))]

    # arm 1's checkpoints: the averaged weights after so many train tokens, every one of them new text
    d = trainer("train/a1-lk/result.json")
    if d:
        seen = np.cumsum([x["positions"] for x in map(json.loads, (d / "metrics.jsonl").read_text().splitlines())
                          if "step" in x])
        steps = sorted(int(f.parent.name.split("-")[-2]) for f in RUN.glob("trainer*/replay/a1-lk-[0-9]*-new/score.json"))
        out["curve"] = [{"step": n, "tokens": int(seen[n - 1]), **against("stock", f"a1-lk-{n:06d}")} for n in steps]
        out["curve"].append({"step": len(seen), "tokens": int(seen[-1]), **out["arms"]["a1-lk"]["ema"]})

    if (L / "stock-new/accept.parquet").exists():  # the same stock weights and rollouts, on an RTX 5090 and on this Mac
        out["trainer_vs_mac"] = versus(read(L / "stock-new")[0], R["stock", "new"], meta["new"], sel["new"], ("test",))["primary"]
    return out


def cost():
    """What each rented machine cost, from the run's rent, destroy and stop events: hours at its price, without
    traffic or the disk of a stopped machine. One still running is counted until now."""
    ev = [json.loads(x) for x in (RUN / "manifest/offers.jsonl").read_text().splitlines() if x.strip()]
    end = {e["id"]: e["t"] for e in ev if e["event"] in ("destroy", "stop")}
    rows = []
    for e in ev:
        if e["event"] == "rent":
            h = (end.get(e["id"], time.time()) - e["t"]) / 3600
            rows.append({"role": e["role"], "id": e["id"], "gpu": e["gpu"], "where": e["geolocation"], "dph": round(e["dph"], 4),
                         "hours": round(h, 2), "usd": round(h * e["dph"], 2), "released": e["id"] in end})
    return rows


def dataset(name, rows, inputs):
    """A dataset of the page (Flash-3 Pilot Outcome): its rows and, as meta, the script that made them and what it
    read."""
    d = OUT / "page/data"
    d.mkdir(parents=True, exist_ok=True)
    meta = [{"label": "reports/flash-3/analysis.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}]
    keys = list(dict.fromkeys(k for r in rows if r for k in r))  # every row with every column: a mark names a column of the dataset
    (d / f"{name}.json").write_text(json.dumps({"rows": [{k: r.get(k) for k in keys} for r in rows if r], "meta": meta},
                                               allow_nan=False, default=float))


def flat(v, **k):
    """One of versus()'s results as a flat row: the primary score, thinking text under rule A, and the default sampler
    and thinking text under rule C with either draft at its best temperature."""
    if not v or not v["primary"]:
        return None
    tri = lambda g, n: {n: g["gain_pct"], n + "_lo": g["lo_pct"], n + "_hi": g["hi_pct"]} if g else {}
    row = {**k, **tri(v["primary"], "gain"), "rollouts": v["primary"]["rollouts"], "stock_tau": v["primary"]["stock"],
           "tau": v["primary"]["tuned"], **tri(v["profiles"].get("thinking"), "thinking")}
    row |= tri(v["profiles"].get("mesh-default"), "a_default")
    for prof, n in (("mesh-default", "default"), ("thinking", "thinking")):
        c = v["rule_c"].get(prof)
        if c:  # c_: both under C; alone_: the rule with the stock draft, together_: rule and draft, against rule A today
            row |= {**tri(c, "c_" + n), "alone_" + n: c["rule_alone_pct"], "together_" + n: c["together_pct"],
                    "t_stock_" + n: c["stock_at"], "t_draft_" + n: c["tuned_at"]}
    return row


def page(data):
    """The page's datasets, flat rows of what main() worked out. A row's key names it in a mark."""
    T = "runs/flash-3/trainer*/replay (draftkit replay of each arm on the trainers), against the stock draft's replay there"
    A = data.get("arms", {})
    where = lambda r, rd: (r.get(READINGS[rd][0]) or {}).get(READINGS[rd][1])
    dataset("arms", [flat(where(r[w], rd), key=f"{a}.{w}.{rd}", arm=a, name=NAMES[a], weights=w, reading=rd,
                          reading_name=READINGS[rd][2], loss=r["loss"], lr=r["lr"], tokens_m=round(r["tokens"] / 1e6, 2),
                          steps=r["steps"], trainer=r["trainer"])
                     for a, r in A.items() for w in ("ema", "last") for rd in READINGS], T)
    dataset("pairs", [flat(where(r, rd), key=f"{k}.{rd}", pair=k, title=r["title"], base=r["base"], draft=r["draft"],
                           reading=rd, reading_name=READINGS[rd][2])
                      for k, r in data.get("pairs", {}).items() for rd in READINGS], T)
    kinds = [("Arm 8, all 24 kinds", where(A.get("a8-all24", {}).get("ema", {}), "held")),
             ("Arm 7, the old six", where(A.get("a7-old6", {}).get("ema", {}), "held")),
             ("Arm 1, every token", where(A.get("a1-lk", {}).get("ema", {}), "held")),
             ("Flash-2's checkpoint", data["baselines"]["lk-served"]["held"]),
             ("Arm 8 over arm 7", where(data.get("pairs", {}).get("breadth", {}), "held"))]
    dataset("kinds", [{"key": f"{src}.{n}", "source": src, "group": "old six" if src in OLD_SIX else "new kind",
                       "draft": n, "gain": g["gain_pct"], "lo": g["lo_pct"], "hi": g["hi_pct"], "rollouts": g["rollouts"],
                       "stock_tau": g["stock"]}
                      for n, v in kinds if v for src, g in v["sources"].items()],
            T + "; flash-2's checkpoint from runs/flash-3/local/replay (this Mac). Test and the checking half of eval together")
    curve = [flat(where(c, rd), key=f"arm1.{c['step']}.{rd}", series="Arm 1, averaged weights", step=c["step"],
                  tokens_m=round(c["tokens"] / 1e6, 3), reading=rd, reading_name=READINGS[rd][2])
             for c in data.get("curve", []) for rd in READINGS]
    curve += [{"key": f"flash2.{c['tokens']}.{rd}", "series": "Flash-2, each size 952 steps", "tokens_m": round(c["tokens"] / 1e6, 3),
               "reading": rd, "reading_name": READINGS[rd][2], "gain": g["gain_pct"], "gain_lo": g["lo_pct"], "gain_hi": g["hi_pct"],
               "rollouts": g["rollouts"]}
              for c in data.get("flash2_sizes", []) for rd in ("old_eval", "old_transfer") for g in [c[READINGS[rd][1]]]]
    dataset("curve", curve, T + "; arm 1's kept checkpoints. Flash-2's sizes from runs/flash-2/trainer/replay")
    dataset("paths", [{"key": f"{a}.{c['step']}.{c['weights']}", "arm": a, "name": NAMES[a], "step": c["step"],
                       "weights": c["weights"], "share": round(c["step"] / r["steps"], 4),
                       "tokens_m": round(r["tokens"] * c["step"] / r["steps"] / 1e6, 3),
                       **{f"{n}{x}": c[n][f"gain{x}_pct"] for n in ("old", "new", "thinking") for x in ("", "_c")}}
                      for a, r in A.items() for c in r["checkpoints"]],
            "runs/flash-3/trainer*/train/<arm>/result.json: each checkpoint's score on the selection rollouts")
    files = []
    for sets, by_split in data["gguf"].items():
        for split, by_file in by_split.items():
            rd = "test" if sets == "test" else "old_" + split
            for q, r in by_file.items():
                for m, v in r["vs_todays_file"].items():
                    like = r["final_vs_stock" if m == "final" else "tuned_vs_stock"] if m != "stock" else None
                    f32 = r["file_vs_float32"].get(m)
                    files.append({**flat(v, key=f"{m}.{q}.{rd}", draft=m, file=q, mb=MB.get(q), reading=rd,
                                         reading_name=READINGS[rd][2]),
                                  **({"like": like["primary"]["gain_pct"], "like_lo": like["primary"]["lo_pct"],
                                      "like_hi": like["primary"]["hi_pct"]} if like else {}),
                                  **({"vs_f32": f32["gain_pct"], "vs_f32_lo": f32["lo_pct"], "vs_f32_hi": f32["hi_pct"]} if f32 else {})})
    dataset("files", files, "runs/flash-3/local/replay: each GGUF file through llama.cpp on this Mac, against bartowski's "
                            "Q4_K_M of the stock draft (the file the mesh loads today); float32 is PyTorch")
    # the final draft: the chosen arm's averaged weights on every reading, and as files against today's file
    fin, final = data.get("final", {}).get("arm"), []
    for rd in READINGS if fin else ():
        r = flat(where(A[fin]["ema"], rd), key=rd, arm=fin, name=NAMES[fin], reading_name=READINGS[rd][2])
        by_file = data["gguf"].get("test" if rd == "test" else "old", {}).get("test" if rd == "test" else rd[4:], {}) \
            if rd == "test" or rd.startswith("old_") else {}
        for q, n in (("Q4_K_M-mix", "q4"), ("Q8_0", "q8"), ("bf16", "bf16"), ("float32", "f32")):
            for col, v in ((n, (by_file.get(q, {}).get("vs_todays_file") or {}).get("final")),
                           ("like_" + n, by_file.get(q, {}).get("final_vs_stock"))):
                if r and v:
                    r |= {col: v["primary"]["gain_pct"], col + "_lo": v["primary"]["lo_pct"], col + "_hi": v["primary"]["hi_pct"]}
        final.append(r)
    final = [r for r in final if r]
    dataset("final", final, T + "; its files from runs/flash-3/local/replay, against today's file and against the stock draft's file of the same kind")

    # flash-1's measured ring with each file's tokens per pass (draftkit.project): speed against no draft, the mean of
    # greedy text under G and the default sampler under A, each at its best draft length
    ring = []
    for rd, split in (("test", "test"), ("old_eval", "eval")):
        best = project.project(RUN / "local/replay", "runs/flash-1/mesh", split=split, out=RUN / f"local/ring-{rd}")["best"]
        tail = "test" if rd == "test" else "old"
        for key, label, d in (("today", "Today's file", f"stock-bartowski-{tail}"), ("final-q4", "Final draft, Q4_K_M as exported", f"final-Q4_K_M-mix-{tail}"),
                              ("final-q8", "Final draft, Q8_0", f"final-Q8_0-{tail}"), ("flash2-q4", "Flash-2's checkpoint, Q4_K_M as exported", f"lk-served-Q4_K_M-mix-{tail}"),
                              ("stock-q4", "Stock draft, Q4_K_M as exported", f"stock-Q4_K_M-mix-{tail}")):
            b = [best.get(f"{d} {prof}/{rule}") for prof, rule in PRIMARY]
            if all(b):
                ring.append({"key": f"{key}.{rd}", "draft": label, "reading": rd,
                             "reading_name": "New test set" if rd == "test" else "Flash-1's eval, all of it",
                             "speed": round(float(np.mean([x["speed"] for x in b])), 3),
                             "tokens_per_s": round(float(np.mean([x["tokens_per_s"] for x in b])), 2),
                             "gamma_greedy": b[0]["gamma"], "gamma_default": b[1]["gamma"]})
    dataset("ring", ring, "runs/flash-1/mesh/summary.json (ring pass times and the draft step, measured 2026-11-26) and each file's tau.csv; "
                          "the draft step is the stock Q4_K_M file's 4.38 ms for every file")

    # the plan's questions (section 7), each with what it asked and what was measured
    f, P, R = {r["key"]: r for r in final}, data.get("pairs", {}), {r["key"]: r for r in ring}
    q = []
    ask = lambda key, question, read_on, asks, unit, value, lo, hi, holds: q.append(
        {"key": key, "question": question, "read_on": read_on, "asks": asks, "unit": unit, "value": value, "lo": lo, "hi": hi,
         "verdict": "holds" if holds else "fails"})
    for rd, need, name in (("old_eval", 10, "eval"), ("old_transfer", 5, "transfer")):
        if rd in f:
            ask("g3a_" + name, f"G3 (a), as written: flash-1's {name}", "the final draft over the stock draft, rules G and A", f"+{need}%",
                "pct", f[rd]["gain"], f[rd]["gain_lo"], f[rd]["gain_hi"], f[rd]["gain"] >= need)
    b = where(P.get("breadth", {}), "new_eval")
    if b:
        g = b["primary"]
        ask("breadth", "Does breadth pay?", "new eval: all 24 kinds over the old six at equal tokens (arm 8 over arm 7)", "at least +0.5 points",
            "pts", g["gain_pct"], g["lo_pct"], g["hi_pct"], g["gain_pct"] >= 0.5)
    d = where(P.get("depth", {}), "test")
    if d and "a8-all24" in A and "a1-lk" in A:
        g, n = d["primary"], float(np.log2(A["a1-lk"]["tokens"] / A["a8-all24"]["tokens"]))
        ask("depth", "Does depth pay?", f"new test set: every token over T of them (arm 1 over arm 8), {n:.2f} doublings apart",
            "above 0.5 points a doubling", "pts", round(g["gain_pct"] / n, 3), round(g["lo_pct"] / n, 3), round(g["hi_pct"] / n, 3), g["gain_pct"] / n > 0.5)
    if "like_q4" in f.get("test", {}):
        t = f["test"]
        ask("ships", "Does it survive shipping?", "new test set: the 4-bit export over the stock draft's, as a share of the float32 gain", "at least 80%",
            "share", round(100 * t["like_q4"] / t["gain"], 1), None, None, t["like_q4"] / t["gain"] >= 0.8)
    if "final-q4.test" in R and "today.test" in R:
        v = R["final-q4.test"]["speed"]
        ask("speed", "Speed, G3 (b)", "flash-1's ring times with the final draft's 4-bit file, new test set", f"1.2× no draft, and above today's file at {R['today.test']['speed']:.2f}×",
            "x", v, None, None, v >= 1.2 and v > R["today.test"]["speed"])
    dataset("questions", q, "the datasets final, pairs and ring; reports/flash-3/plan.md, section 7, for what each question asks")

    notes = {64095713: "Never started: its host failed to build the container. Removed after 24 minutes."}
    cost = [{**c, "key": f"{c['role']}.{c['id']}", "note": notes.get(c["id"], "" if c["released"] else "Still running")} for c in data["cost"]]
    cr = json.loads((RUN / "manifest/credit.json").read_text())  # the account's credit before and after the trainers
    cost.append({"key": "all", "role": "all", "hours": round(sum(c["hours"] for c in data["cost"]), 2), "usd": round(sum(c["usd"] for c in data["cost"]), 2),
                 "by_credit": round(sum(c["usd"] for c in data["cost"] if c["role"] == "teacher") + cr["before_trainers"] - cr["after_trainers"], 2),
                 "trainers_by_credit": round(cr["before_trainers"] - cr["after_trainers"], 2)})
    dataset("machines", cost, "runs/flash-3/manifest/offers.jsonl: rent, destroy and stop events; hours at the rented price, without traffic. "
            "runs/flash-3/manifest/credit.json: the account's credit before and after the trainers")
    rec = json.loads((OUT / "recording.json").read_text())
    dataset("recording", [{"key": "total.all", "by": "total", "name": "all", "train_tokens": rec["train"]["tokens"], "train_rollouts": rec["train"]["rollouts"],
                           "held_rollouts": sum(rec[x]["rollouts"] for x in ("eval", "test", "transfer")),
                           "held_tokens": sum(rec[x]["tokens"] for x in ("eval", "test", "transfer"))}] + [{"key": f"{by}.{n}", "by": by, "name": n, "group": "old six" if n in OLD_SIX else "new kind" if by == "source" else "",
                           **{f"{split}_{x}": rec[split][by + "s"].get(n, {}).get(x, 0) for split in rec for x in ("rollouts", "tokens")}}
                          for by in ("source", "profile") for n in rec["train"][by + "s"]],
            "runs/flash-3/teacher/rollouts (reports/flash-3/recording.py)")


def table(title, rows, cols):
    print(f"\n{title}")
    for name, r in rows:
        print(f"  {name:26s} " + "  ".join(c(r) for c in cols))


def pm(g):
    return f"{g['gain_pct']:+.2f}% [{g['lo_pct']:+.2f}, {g['hi_pct']:+.2f}]" if g else "-"


def main():
    L = RUN / "local/replay"
    data = {"run": RUN.name, "baselines": {}, "gguf": {}}

    # The baselines on the new held-out sets: what the six old kinds of text already give on the 18 new
    S, meta = read(L / "stock-new")
    sel = new_selecting(meta)
    for name in ("lk-served", "standard"):
        T, _ = read(L / f"{name}-new")
        data["baselines"][name] = {"test": versus(S, T, meta, sel, ("test",)),
                                   "held": versus(S, T, meta, sel, ("test", "eval")),
                                   "eval_checking": versus(S, T, meta, sel, ("eval",)),
                                   "transfer": versus(S, T, meta, sel, ("transfer",))}
    for split in ("test", "eval_checking", "transfer"):
        table(f"flash-2's checkpoints on the new {split} rollouts, against the stock draft",
              [(n, b[split]) for n, b in data["baselines"].items()],
              [lambda r: f"G/A {pm(r['primary'])}",
               lambda r: f"thinking A {pm(r['profiles'].get('thinking'))}",
               lambda r: "C: " + ", ".join(f"{p} {pm(g)} at {g['stock_at']:g}/{g['tuned_at']:g}" for p, g in r["rule_c"].items())])
    b = data["baselines"]["lk-served"]["test"]["sources"]
    table("lk-served on test by source (new kinds, then the six it trained on)",
          sorted(b.items(), key=lambda kv: (kv[0] in OLD_SIX, -kv[1]["gain_pct"])),
          [lambda r: f"n={r['rollouts']:3d}  stock {r['stock']:.3f}  {pm(r)}"])

    # The files the mesh would load, through llama.cpp: bf16, Q8_0, Q4_K_M and a Q4_K_M quantized with an importance
    # matrix of train text, of the stock draft, of flash-2's lk-served checkpoint and of flash-3's final weights (the
    # chosen arm's average: its float32 replays are the trainer's, linked as final-new and final-f32-old), and the
    # file the mesh loads today, bartowski's Q4_K_M of the stock draft. Each against the float32 weights in PyTorch, the tuned file
    # against the stock file of its kind, and either against today's file.
    for sets, f32, selecting, splits in (("old", "{}-f32-old", old_selecting, ("eval", "transfer")),
                                         ("test", "{}-new", new_selecting, ("test",))):
        where = lambda m, q: L / (f32.format(m) if q == "float32" else f"{m}-{q}-{sets}")
        R = {(m, q): read(where(m, q)) for m in ("stock", "lk-served", "final") for q in FILES
             if (where(m, q) / "accept.parquet").exists()}
        if ("stock", "bartowski") not in R:
            continue
        today, meta = R["stock", "bartowski"]
        sel = selecting(meta)
        one = lambda S, T, split: versus(S, T, meta, sel, (split,))
        rows = []
        for split in splits:
            for q in FILES:
                have = [m for m in ("stock", "lk-served", "final") if (m, q) in R]
                if not have:
                    continue
                like = lambda m: one(R["stock", q][0], R[m, q][0], split) if {"stock", m} <= set(have) else None
                row = {"tuned_vs_stock": like("lk-served"), "final_vs_stock": like("final"),
                       "file_vs_float32": {m: one(R[m, "float32"][0], R[m, q][0], split)["primary"]
                                           for m in have if (m, "float32") in R},
                       "vs_todays_file": {m: one(today, R[m, q][0], split) for m in have}}
                data["gguf"].setdefault(sets, {}).setdefault(split, {})[q] = row
                rows.append((f"{split} {q}", row))
        of = lambda r, k, m: pm((r[k] or {}).get(m))
        table(f"the files on the {sets} sets: lk-served against stock as the same kind of file, each against float32",
              rows, [lambda r: f"G/A {of(r, 'tuned_vs_stock', 'primary')}",
                     lambda r: f"thinking A {pm(((r['tuned_vs_stock'] or {}).get('profiles') or {}).get('thinking'))}",
                     lambda r: f"final G/A {of(r, 'final_vs_stock', 'primary')}",
                     lambda r: f"vs float32: stock {of(r, 'file_vs_float32', 'stock')}, tuned {of(r, 'file_vs_float32', 'lk-served')}"])
        table(f"the files on the {sets} sets against the file the mesh loads today (bartowski's Q4_K_M of stock)",
              rows, [lambda r: "  ".join(f"{m} G/A {pm(v['primary'])}, thinking A {pm(v['profiles'].get('thinking'))}"
                                         for m, v in r["vs_todays_file"].items())])

    if trainer("replay/stock-new/score.json") and trainer("replay/stock-old/score.json"):
        data |= arms(L)
        g = lambda r, sets, split, *k: pm(reduce(lambda x, y: (x or {}).get(y), k, r.get(sets, {}).get(split)))
        cols = [lambda r: f"test {g(r, 'new', 'test', 'primary')}",
                lambda r: f"new eval {g(r, 'new', 'eval_checking', 'primary')}",
                lambda r: f"new transfer {g(r, 'new', 'transfer', 'primary')}",
                lambda r: f"old eval {g(r, 'old', 'eval_checking', 'primary')}",
                lambda r: f"old transfer {g(r, 'old', 'transfer', 'primary')}",
                lambda r: f"thinking A, test {g(r, 'new', 'test', 'profiles', 'thinking')}"]
        for w in ("ema", "last"):
            table(f"the arms, {w} weights, against the stock draft on the trainer, rules G and A",
                  [(a, r[w]) for a, r in data["arms"].items()], cols)
        table("one draft against another", [(v["title"][:26], v) for v in data["pairs"].values()], cols)
        table("arm 1's checkpoints (averaged weights), against the stock draft",
              [(f"{c['tokens'] / 1e6:5.1f}M tokens", c) for c in data["curve"]], cols)
        print("\nfinal:", data.get("final"), "\ntrainer's stock replay against this Mac's, test:", pm(data.get("trainer_vs_mac")))
    data["cost"] = cost()
    table("rented", [(c["role"], c) for c in data["cost"]],
          [lambda c: f"{c['gpu']}, {c['where']}: {c['hours']:.2f} h at ${c['dph']:.3f} = ${c['usd']:.2f}{'' if c['released'] else ' so far'}"])
    (OUT / "data.json").write_text(json.dumps(data, indent=1) + "\n")
    page(data)


if __name__ == "__main__":
    main()
