"""Every number of reports/flash-2/report.md and of its page, from the raw files of the run:
    uv run python reports/flash-2/analysis.py [runs/flash-2 [out dir]]
writes reports/flash-2/data.json (everything, nested) and reports/flash-2/page/data/<name>.json (the page's datasets:
rows, and this script as their meta). It reads <run>/trainer (the sweep's logs and results, each replay's accepts per
position, the rollouts), <run>/manifest/offers.jsonl and <run>/gpu.csv, run flash-1's ring measurements for the
projection, its prompt manifest for the train prompts not yet recorded and its own gains for the comparison. It changes
nothing under runs/ but <run>/mesh/project.*, which draftkit project writes.

trainer/train is the kit's sweep (infra/pilot.sh trainer). trainer/train-below holds the rates run after it, below the
sweep's lowest, through the same code (trainer/extras.sh): they are rows like the others, marked in_sweep false.

A replay is named after its configuration; replay/pilot is the sweep's chosen checkpoint and takes that run's name.
Gains are of tokens per pass at 4 drafted tokens, tau(4), a draft against the stock draft on the same rollouts, with
a 95% interval from resampling rollouts. The primary score averages rule G on greedy text and rule A at the mesh's
default sampler; "under C" reads the default sampler under rule C instead."""
import csv
import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from draftkit import project, replay, shards

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/flash-2")
R, OUT = RUN / "trainer", Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent)
PROFILES = ("greedy", "mesh-default", "card-instruct", "thinking")
KINDS = ["rate", "embeddings", "seed", "served", "select", "curve"]
BOOT = 2000
REVIEW = {"tokens": 4e6, "hours": 7.4, "dollars": 14}  # recording more, as reports/flash-1/training-review.md prices it in 3.2
pct = lambda x: 100 * x


def kind(name, cfg):
    if "-data" in name:
        return "curve"
    if "-top" in name:
        return "select"
    if "-seed" in name:
        return "seed"
    if name.endswith("-emb"):
        return "embeddings"
    return "served" if "eta" in cfg["loss"] else "rate"


def training(d, loss_names):
    """One configuration: its settings, every checkpoint's row, and the training log in fortieths of the run."""
    cfg, res = json.loads((d / "config.json").read_text()), json.loads((d / "result.json").read_text())
    log = [json.loads(x) for x in open(d / "metrics.jsonl")]
    start = max(i for i, x in enumerate(log) if x.get("checkpoint", {}).get("step") == 0)  # a restart appends
    steps = [x for x in log[start:] if "loss" in x]
    width = max(1, len(steps) // 40)
    bins = [{"from": b[0]["step"], "step": b[-1]["step"], "epoch": b[0]["epoch"] + 1,
             "loss": float(np.mean([x["loss"] for x in b])), "grad_norm": float(np.mean([x["grad_norm"] for x in b])),
             "lr_now": b[-1]["lr"]} for b in (steps[i:i + width] for i in range(0, len(steps), width))]
    dt = np.diff([0.0] + [x["s"] for x in steps])
    plain = dt < 4 * np.median(dt)  # a step that follows a checkpoint carries its evaluation
    first = [x["loss"] for x in steps if x["epoch"] == 0]
    return {"name": d.name, "kind": kind(d.name, cfg), "loss": cfg["loss"],
            "loss_name": next(n for n, w in loss_names.items() if w == cfg["loss"]), "lr": cfg["lr"],
            "steps": cfg["steps"], "rollouts": cfg["rollouts"], "tokens": res["tokens"], "seed": cfg.get("seed", 0),
            "freeze_embeddings": cfg.get("freeze_embeddings", True), "select": cfg.get("select"),
            "stock": res["stock"], "best": res["best"], "checkpoints": res["checkpoints"], "log": bins,
            "loss_by_epoch": [float(np.mean([x["loss"] for x in steps if x["epoch"] == e]))
                              for e in sorted({x["epoch"] for x in steps})],
            "loss_first_epoch_halves": [float(np.mean(first[:len(first) // 2])), float(np.mean(first[len(first) // 2:]))],
            "steps_per_epoch": sum(1 for x in steps if x["epoch"] == 0),  # a share of the data has shorter epochs
            "positions_per_step": float(np.mean([x["positions"] for x in steps])),
            "positions_per_s": float(np.sum([x["positions"] for x, ok in zip(steps, plain) if ok]) / dt[plain].sum()),
            "eval_s": float(np.median(dt[~plain]) - np.median(dt[plain])) if (~plain).any() else None,
            "minutes": steps[-1]["s"] / 60, "began_t": (d / "config.json").stat().st_mtime}


def tp(accs, g=4):
    """Per rollout: the tokens a draft can win (all but the first) and the expected passes at gamma g."""
    n = np.array([len(a) for a in accs])
    A = np.zeros((len(accs), n.max()))
    for i, a in enumerate(accs):
        A[i, :len(a)] = a
    return np.maximum(n - 1, 0).astype(float), replay.passes(A, n, g)[0][:, g - 1]


def arm(path):
    """A replay as {(sample_id, rule): (tokens, passes at gamma 4, its accepts if the rule is G or A, their sum, their
    number)}."""
    out = {}
    rows = pq.read_table(path / "accept.parquet").to_pylist()
    for rule in "GABC":
        xs = [x for x in rows if x["rule"] == rule]
        if xs:
            t, p = tp([np.asarray(x["acc"], np.float64) for x in xs])
            for x, ti, pi in zip(xs, t, p):
                a = np.asarray(x["acc"], np.float32)
                out[(x["sample_id"], rule)] = (ti, pi, a if rule in "GA" else None, float(a.sum()), len(a))
    return out


def ratio(d, ids, rule, idx=None):
    t, p = (np.array([d[(i, rule)][j] for i in ids]) for j in (0, 1))
    return t.sum() / p.sum() if idx is None else t[idx].sum(1) / p[idx].sum(1)


def compare(S, T, groups, seed):
    """tau(4) of T against S over a list of (ids, rule) parts, averaged over the parts as the primary score is, with a
    paired 95% interval from resampling rollouts within each part."""
    rng = np.random.default_rng(seed)
    s = np.mean([ratio(S, ids, rule) for ids, rule in groups])
    t = np.mean([ratio(T, ids, rule) for ids, rule in groups])
    bs, bt = [], []
    for ids, rule in groups:
        idx = rng.integers(0, len(ids), (BOOT, len(ids)))
        bs.append(ratio(S, ids, rule, idx))
        bt.append(ratio(T, ids, rule, idx))
    g = np.mean(bt, 0) / np.mean(bs, 0) - 1
    return {"rollouts": int(sum(len(ids) for ids, _ in groups)), "stock": float(s), "tuned": float(t),
            "gain_pct": pct(t / s - 1), "lo_pct": pct(np.percentile(g, 2.5)), "hi_pct": pct(np.percentile(g, 97.5))}


def dataset(name, rows, inputs):
    """A dataset of the page: its rows and, as meta, the script that made them and what it read."""
    d = OUT / "page/data"
    d.mkdir(parents=True, exist_ok=True)
    meta = [{"label": "reports/flash-2/analysis.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}]
    (d / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, allow_nan=False, default=float))


def main():
    data = {"run": RUN.name}
    OUT.mkdir(parents=True, exist_ok=True)
    losses = json.loads(next((R / "train").glob("*/config.json")).read_text())["losses"]
    found = [p.parent for g in ("train/*/result.json", "train-below/mix-lr*/result.json") for p in R.glob(g)]
    configs = sorted(({**training(d, losses), "sweep": d.parent.name == "train"} for d in found),
                     key=lambda c: (KINDS.index(c["kind"]), c["lr"], c["name"]))
    sw = json.loads((R / "train/sweep.json").read_text()) if (R / "train/sweep.json").exists() else None
    best = sw["best"]["run"] if sw else max((c for c in configs if c["kind"] == "rate"), key=lambda c: c["best"]["score"])["name"]
    by = {c["name"]: c for c in configs}
    stock = by[best]["stock"]
    frac = lambda c: c["rollouts"] / by[best]["rollouts"]
    data |= {"sweep": sw, "configs": configs, "chosen": best}

    # the sweep as rows: each configuration's kept checkpoint on the selection rollouts, against the stock draft there
    rel = lambda r, k: pct(r[k] / stock[k] - 1)
    sweep_rows = [{
        "run": c["name"], "kind": c["kind"], "in_sweep": c["sweep"], "loss": c["loss_name"], "lr": c["lr"], "seed": c["seed"],
        "embeddings": "frozen" if c["freeze_embeddings"] else "trained", "select": c["select"], "fraction": frac(c),
        "tokens": c["tokens"], "rollouts": c["rollouts"], "steps": c["steps"], "epochs": c["steps"] / c["steps_per_epoch"],
        "best_step": c["best"]["step"], "score": c["best"]["score"], "score_c": c["best"]["score_c"],
        "kl": c["best"]["kl"], "tv": c["best"]["tv"], "agree_pct": pct(c["best"]["agree"]),
        "fixed_pct": pct(c["best"]["fixed"]), "broken_pct": pct(c["best"]["broken"]),
        "score_gain_pct": rel(c["best"], "score"), "score_c_gain_pct": rel(c["best"], "score_c"),
        "kl_change_pct": rel(c["best"], "kl"), "tv_change_pct": rel(c["best"], "tv"),
        "agree_pts": pct(c["best"]["agree"] - stock["agree"]),
        "last_score_gain_pct": rel(c["checkpoints"][-1], "score"), "last_score_c_gain_pct": rel(c["checkpoints"][-1], "score_c"),
        "loss_first_half": c["loss_first_epoch_halves"][0], "loss_second_half": c["loss_first_epoch_halves"][1],
        "loss_epoch_1": c["loss_by_epoch"][0], "loss_epoch_2": c["loss_by_epoch"][1] if c["kind"] != "curve" else None,
        "positions_per_s": c["positions_per_s"], "eval_s": c["eval_s"], "minutes": c["minutes"],
        "chosen": c["name"] == best} for c in configs]
    ck_rows = [{"run": c["name"], "kind": c["kind"], "lr": c["lr"], "step": x["step"], "score": x["score"],
                "score_c": x["score_c"], "kl": x["kl"], "tv": x["tv"], "agree_pct": pct(x["agree"]),
                "fixed_pct": pct(x.get("fixed", 0.0)), "broken_pct": pct(x.get("broken", 0.0)),
                "score_gain_pct": rel(x, "score"), "score_c_gain_pct": rel(x, "score_c"),
                "kl_change_pct": rel(x, "kl"), "tv_change_pct": rel(x, "tv")}
               for c in configs for x in [{"step": 0, **c["stock"]}] + c["checkpoints"]]
    loss_rows = [{"run": c["name"], "kind": c["kind"], "lr": c["lr"], **b} for c in configs for b in c["log"]]
    full = [c for c in configs if c["kind"] != "curve"]
    summary = {"selection_rollouts": json.loads((R / f"train/{best}/config.json").read_text())["replay_rollouts"],
               "stock_score": stock["score"], "stock_score_c": stock["score_c"], "stock_kl": stock["kl"],
               "stock_tv": stock["tv"], "stock_agree_pct": pct(stock["agree"]), "chosen_run": best,
               "checkpoint": f"{best}/{by[best]['best']['ckpt']}", "score": by[best]["best"]["score"],
               "lr": by[best]["lr"], "pilot_tokens": by[best]["tokens"], "train_rollouts": by[best]["rollouts"],
               "suggested_tokens": sw["suggested_tokens"] if sw else None,
               "configurations": sum(c["sweep"] for c in configs), "added_below": sum(not c["sweep"] for c in configs),
               "steps": by[best]["steps"], "steps_per_epoch": by[best]["steps_per_epoch"],
               "positions_per_step": by[best]["positions_per_step"],
               "positions_per_s": float(np.mean([c["positions_per_s"] for c in full])),
               "eval_s": float(np.mean([c["eval_s"] for c in full])),
               "minutes_per_configuration": float(np.mean([c["minutes"] for c in full])),
               "lowest_lr": min(c["lr"] for c in configs if c["kind"] == "rate" and c["sweep"]),
               "highest_lr": max(c["lr"] for c in configs if c["kind"] == "rate" and c["sweep"])}
    data["summary"] = summary

    # the rollouts: who is in which group, which eval rollouts chose checkpoints, and the ceiling of rules G and A
    rows = shards.load(shards.paths(R / "rollouts", ["eval", "transfer"]),
                       columns=["sample_id", "split", "profile", "gen_ids", "top_ids"])
    meta = {r["sample_id"]: r for r in rows}
    data["heldout"] = [{"split": s, "prompts": len({r["sample_id"].rsplit("/", 1)[0] for r in xs}), "rollouts": len(xs),
                        "tokens": int(sum(len(r["gen_ids"]) for r in xs)), **{p: sum(r["profile"] == p for r in xs) for p in PROFILES}}
                       for s in ("eval", "transfer") for xs in [[r for r in rows if r["split"] == s]]]
    chose ={r["sample_id"] for p in ("greedy", "mesh-default")
             for r in [x for x in rows if x["split"] == "eval" and x["profile"] == p][:summary["selection_rollouts"] // 2]}
    oracle = {}
    for rule in "GA":
        xs = [r for r in rows if len(r["gen_ids"]) >= 2 and (r["profile"] == "greedy") == (rule == "G")]
        t, p = tp([(r["gen_ids"] == r["top_ids"][:, 0]).astype(np.float64) for r in xs])
        oracle.update({(r["sample_id"], rule): (ti, pi) for r, ti, pi in zip(xs, t, p)})

    arms = {(best if p.parent.name == "pilot" else p.parent.name): arm(p.parent)
            for p in sorted((R / "replay").glob("*/accept.parquet"))}
    S = arms.pop("stock")
    ids_of = lambda split, profile, rule, keep=None: [i for (i, r) in S if r == rule and meta[i]["split"] == split and
                                                      meta[i]["profile"] == profile and (keep is None or keep(i))]
    parts = lambda split, rule, keep=None: [(ids_of(split, "greedy", "G", keep), "G"),
                                            (ids_of(split, "mesh-default", rule, keep), rule)]
    primary_rows, gain_rows, versus_rows = [], [], []
    for name, T in arms.items():
        seed = 0
        for split in ("eval", "transfer"):
            for profile in PROFILES:
                for rule in (["G"] if profile == "greedy" else ["A", "B", "C"]):
                    ids, seed = ids_of(split, profile, rule), seed + 1
                    d = compare(S, T, [(ids, rule)], seed)
                    d |= {"tokens": int(sum(S[(i, rule)][0] for i in ids)),
                          "accept_stock_pct": pct(sum(S[(i, rule)][3] for i in ids) / sum(S[(i, rule)][4] for i in ids)),
                          "accept_tuned_pct": pct(sum(T[(i, rule)][3] for i in ids) / sum(T[(i, rule)][4] for i in ids))}
                    if rule in "GA":
                        s_, t_ = (np.concatenate([x[(i, rule)][2] for i in ids]) > 0 for x in (S, T))
                        c = float(ratio(oracle, ids, rule))
                        d |= {"fixed_pct": pct((~s_ & t_).mean()), "broken_pct": pct((s_ & ~t_).mean()), "ceiling": c,
                              "gap_closed_pct": pct((d["tuned"] - d["stock"]) / (c - d["stock"]))}
                    gain_rows.append({"arm": name, "split": split, "profile": profile, "rule": rule, **d})
            for rule in "ABC":  # the primary score, and what it would be on a mesh that builds B or C
                d = compare(S, T, parts(split, rule), 100 + seed)
                if rule == "A":  # the most rules G and A allow: a draft that proposes the target's own top token
                    d["ceiling"] = float(np.mean([ratio(oracle, ids, r) for ids, r in parts(split, rule)]))
                primary_rows.append({"arm": name, "split": split, "rule": rule, **d})
        for label, keep in (("eval-chose", lambda i: i in chose), ("eval-unseen", lambda i: i not in chose)):
            for rule in "AC":  # the eval rollouts that chose the checkpoints, and the 398 that chose nothing
                primary_rows.append({"arm": name, "split": label, "rule": rule, **compare(S, T, parts("eval", rule, keep), 200)})
    # an arm against another arm on the same rollouts: every arm against the chosen one, a second seed against its
    # first, and each share of the data against the share half its size
    sizes = sorted((c for c in configs if c["name"] in arms and (c["kind"] == "curve" or c["name"] == best)),
                   key=lambda c: c["tokens"])
    pairs = ([(n, best) for n in arms if n != best] +
             [(n, re.sub(r"-seed\d+$", "", n)) for n in arms if by[n]["kind"] == "seed"] +
             [(b["name"], a["name"]) for a, b in zip(sizes, sizes[1:])])
    groups = ([(split, rule, parts(split, rule)) for split in ("eval", "transfer") for rule in "AC"] +
              [("eval-thinking", rule, [(ids_of("eval", "thinking", rule), rule)]) for rule in "AC"])

    def versus(name, T, against, B):
        for split, rule, g in groups:
            d = compare(B, T, g, 300)
            versus_rows.append({"arm": name, "against": against, "split": split, "rule": rule, "rollouts": d["rollouts"],
                                "base": d["stock"], "tuned": d["tuned"], "difference_pct": d["gain_pct"],
                                "lo_pct": d["lo_pct"], "hi_pct": d["hi_pct"]})
    for name, against in dict.fromkeys(p for p in pairs if p[1] in arms):
        versus(name, arms[name], against, arms[against])
    # the two pilots on the same rollouts: this run's stock replay against flash-1's, which should agree, then the
    # chosen checkpoint and each loss made for rule C against flash-1's checkpoint
    F = {a: arm(Path("runs/flash-1/trainer/replay") / a) for a in ("stock", "pilot")}
    versus("stock", S, "flash-1 stock", F["stock"])
    for name in arms:
        if name == best or by[name]["kind"] == "served":
            versus(name, arms[name], "flash-1 pilot", F["pilot"])
    data |= {"primary": primary_rows, "gains": gain_rows, "versus": versus_rows}
    # each size of the learning curve is the first rollouts of the train split in manifest order: its mix of profiles
    train = shards.load(shards.paths(R / "rollouts", ["train"]), columns=["source", "profile", "stop", "prompt_ids", "gen_ids"])
    data["curve_mix"] = [{"run": c["name"], "rollouts": c["rollouts"], "tokens": c["tokens"],
                          **{p: pct(sum(len(r["gen_ids"]) for r in train[:c["rollouts"]] if r["profile"] == p) / c["tokens"])
                             for p in PROFILES}} for c in sizes]
    # what the draft trained on: the train rollouts by prompt source and sampler setting. A rollout whose stop is
    # "limit" ran into the recording's cap on written tokens
    n, cut = np.array([len(r["gen_ids"]) for r in train]), np.array([r["stop"] == "limit" for r in train])
    train_rows = [{"source": s, "profile": p, "rollouts": int(m.sum()), "tokens": int(n[m].sum()),
                   "limit_rollouts": int((m & cut).sum()), "limit_tokens": int(n[m & cut].sum())}
                  for s, p in sorted({(r["source"], r["profile"]) for r in train})
                  for m in [np.array([(r["source"], r["profile"]) == (s, p) for r in train])]]
    data["trainset"] = {"rows": train_rows, "median_tokens": float(np.median(n)), "max_tokens": int(n.max()),
                        "median_prompt_tokens": float(np.median([len(r["prompt_ids"]) for r in train])),
                        "manifest_rollouts": sum(json.loads(x)["split"] == "train" for x in open("runs/flash-1/manifest/prompts.jsonl"))}

    tau_rows = []
    for p in sorted((R / "replay").glob("*/tau.csv")):
        name = best if p.parent.name == "pilot" else p.parent.name
        tau_rows += [{"arm": name, "profile": r["profile"], "rule": r["rule"], "gamma": int(r["gamma"]),
                      "tau": float(r["tau"]), "lo": float(r["lo"]), "hi": float(r["hi"])}
                     for r in csv.DictReader(open(p)) if r["source"] == "all" and r["split"] == "eval"]

    # level 3 on flash-1's measured ring, for every replayed arm
    pr = project.project(R / "replay", "runs/flash-1/mesh", out=RUN / "mesh")
    mesh = json.loads(Path("runs/flash-1/mesh/summary.json").read_text())
    proj_rows = [{"arm": best if r["arm"] == "pilot" else r["arm"], "profile": r["profile"], "rule": r["rule"],
                  "gamma": int(r["gamma"]), "tau": float(r["tau"]), "pass_ms": float(r["pass_ms"]),
                  "tokens_per_s": float(r["tokens_per_s"]), "speed": float(r["speed"])}
                 for r in csv.DictReader(open(RUN / "mesh/project.csv"))]
    ring = {"no_draft_ms": pr["no_draft"]["ms_per_token"], "no_draft_tokens_per_s": pr["no_draft"]["tokens_per_s"],
            "draft_step_ms": pr["t_draft_ms"], "head_row_ms": pr["head_row_ms"], "rollback_ms": pr["t_rollback_ms"],
            "measured_in": "run flash-1, 2026-11-26", "g3b_speed": pr.get("g3b_speed")}
    data |= {"projection": {"ring": ring, "best": {(k.replace("pilot ", best + " ")): {x: v[x] for x in ("gamma", "tau", "tokens_per_s", "speed")}
                                                  for k, v in pr["best"].items()}}, "ring_times_ms": mesh["T_ring_ms"]}

    # ten times the train tokens, carried from the learning curve. A doubling multiplies tokens per pass by 1 + slope:
    # the mean of the last two doublings, each size against the size below it on the same rollouts, or a line through
    # every size. The projection lies between the two. No size above the present one was trained and every size had
    # the same number of steps, so it reaches past what was measured in data and in steps
    def tenfold(split, rule):
        r = np.array([1 + next(x["gain_pct"] for x in primary_rows
                               if (x["arm"], x["split"], x["rule"]) == (c["name"], split, rule)) / 100 for c in sizes])
        steps = {(b["name"], a["name"]) for a, b in zip(sizes[-3:], sizes[-2:])}
        last = float(np.mean([v["difference_pct"] for v in versus_rows
                              if (v["arm"], v["against"]) in steps and (v["split"], v["rule"]) == (split, rule)]))
        fit = float(pct(2 ** np.polyfit(np.log2([c["tokens"] for c in sizes]), np.log2(r), 1)[0] - 1))
        lo, hi = sorted(float(pct(r[-1] * (1 + s / 100) ** np.log2(10) - 1)) for s in (last, fit))
        return {"now": float(pct(r[-1] - 1)), "lo": lo, "hi": hi, "slope_last_pct": last, "slope_fit_pct": fit}
    e = tenfold("eval", "A")
    tau = next(x for x in primary_rows if (x["arm"], x["split"], x["rule"]) == (best, "eval", "A"))
    speed = lambda a: float(np.mean([pr["best"][f"{a} {k}"]["speed"] for k in ("greedy/G", "mesh-default/A")]))  # as G3 (b)
    grown = lambda v, g: v * (1 + g / 100) / (1 + e["now"] / 100)  # what moves with tokens per pass on eval
    tokens, more = by[best]["tokens"], 9 * by[best]["tokens"]
    ten_rows = [{"key": "tokens", "measure": "Train tokens", "unit": "tokens", "now": tokens, "lo": 10 * tokens, "hi": 10 * tokens,
                 "more_tokens": more, "record_hours": more / REVIEW["tokens"] * REVIEW["hours"],
                 "record_dollars": more / REVIEW["tokens"] * REVIEW["dollars"]},
                {"key": "tau", "measure": "Tokens per pass on eval", "unit": "tau", "stock": tau["stock"], "now": tau["tuned"],
                 "lo": grown(tau["tuned"], e["lo"]), "hi": grown(tau["tuned"], e["hi"])},
                {"key": "eval", "measure": "Gain on eval", "unit": "pct", **e},
                {"key": "transfer", "measure": "Gain on transfer", "unit": "pct", **tenfold("transfer", "A")},
                {"key": "eval_c", "measure": "Gain on eval, read under rule C", "unit": "pct", **tenfold("eval", "C")},
                {"key": "speed", "measure": "Speed against no draft", "unit": "x", "stock": speed("stock"), "now": speed("pilot"),
                 "lo": grown(speed("pilot"), e["lo"]), "hi": grown(speed("pilot"), e["hi"])}]
    blank = dict.fromkeys(("stock", "now", "lo", "hi", "slope_last_pct", "slope_fit_pct", "more_tokens", "record_hours", "record_dollars"))
    data["tenfold"] = [{"key": r["key"], "measure": r["measure"], "unit": r["unit"], **blank, **r} for r in ten_rows]

    # flash-1's pilot against its own stock replay, the same rollouts
    f1 = [{"split": x["split"], "profile": x["profile"], "rule": x["rule"], "rollouts": x["rollouts"], "stock": x["stock"],
           "tuned": x["tuned"], "gain_pct": pct(x["gain"]), "lo_pct": pct(x["lo"]), "hi_pct": pct(x["hi"])}
          for x in json.loads(Path("reports/flash-1/review/out/rule_gains.json").read_text())]
    f1 += [{"split": split, "profile": "primary", "rule": rule, **compare(F["stock"], F["pilot"], parts(split, rule), 400)}
           for split in ("eval", "transfer") for rule in "AC"]
    data["flash1"] = f1

    # what it cost, and what the GPU did
    offers = [json.loads(x) for x in open(RUN / "manifest/offers.jsonl")]
    ends = {x["id"]: x["t"] for x in offers if x["event"] == "destroy"}
    files = sum(1 for _ in open(R / "MANIFEST.sha256")) if (R / "MANIFEST.sha256").exists() else None
    size = sum(p.stat().st_size for p in R.rglob("*") if p.is_file())
    worked = max(p.stat().st_mtime for p in (R / "replay").glob("*/score.json"))  # the last replay's end: idle from then on
    machines = [{"role": x["role"], "gpu": x["gpu"].replace(" x ", "× "), "location": x.get("geolocation"), "dph": x["dph"],
                 "rented_t": x["t"], "destroyed_t": ends.get(x["id"]), "work_ended_t": worked,
                 "hours": (ends[x["id"]] - x["t"]) / 3600 if x["id"] in ends else None,
                 "cost": (ends[x["id"]] - x["t"]) / 3600 * x["dph"] if x["id"] in ends else None,
                 "work_hours": (worked - x["t"]) / 3600,
                 "idle_hours": (ends[x["id"]] - worked) / 3600 if x["id"] in ends else None,
                 "idle_cost": (ends[x["id"]] - worked) / 3600 * x["dph"] if x["id"] in ends else None,
                 "files": files, "bytes": size} for x in offers if x["event"] == "rent"]
    if (RUN / "gpu.csv").exists():  # nvidia-smi every 30 s: time (UTC), MiB in use, % busy, W
        g = np.array([[dt.datetime.strptime(v[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()] +
                      [float(x.split()[0]) for x in v[1:]] for v in (line.strip().split(", ") for line in open(RUN / "gpu.csv"))
                      if len(v) == 4 and v[1].split()[0].isdigit()])
        g = g[g[:, 0] <= worked]  # the idle hours after the work say nothing about it
        busy = g[g[:, 2] > 0]
        # the sweep is one process and keeps what it once reserved, so only the time before the configuration that
        # trains the embedding table shows what the others need
        emb = min((c["began_t"] for c in configs if not c["freeze_embeddings"]), default=np.inf)
        machines[-1] |= {"gpu_peak_mib": float(g[:, 1].max()), "gpu_peak_frozen_mib": float(g[g[:, 0] < emb, 1].max()),
                         "gpu_busy_pct": float(np.mean(g[:, 2] > 50) * 100),
                         "gpu_watts": float(busy[:, 3].mean()) if len(busy) else None, "gpu_samples": len(g)}
    data["machines"] = machines

    (OUT / "data.json").write_text(json.dumps(data, indent=1, allow_nan=False, default=float))
    src = f"{R}/train/*/ and {R}/train-below/mix-lr*/: result.json, config.json and metrics.jsonl"
    rep = f"{R}/replay/*/accept.parquet and {R}/rollouts (eval, transfer)"
    dataset("sweep", sweep_rows, src)
    dataset("sweep_summary", [summary], f"{src}; {R}/train/sweep.json")
    dataset("checkpoints", ck_rows, src)
    dataset("loss", loss_rows, f"{R}/train/*/metrics.jsonl and {R}/train-below/mix-lr*/metrics.jsonl")
    dataset("primary", primary_rows, rep)
    dataset("gains", gain_rows, rep)
    dataset("versus", versus_rows, f"{rep}; runs/flash-1/trainer/replay/stock and pilot")
    dataset("tau", [r for r in tau_rows if r["arm"] in ("stock", best) or by.get(r["arm"], {}).get("kind") == "served"],
            f"{R}/replay/*/tau.csv")
    dataset("projection", [r for r in proj_rows if r["arm"] in ("stock", best) or by.get(r["arm"], {}).get("kind") == "served"],
            f"{R}/replay/*/tau.csv; runs/flash-1/mesh/summary.json")
    dataset("ring_summary", [ring], "runs/flash-1/mesh/summary.json")
    dataset("machines", machines, f"{RUN}/manifest/offers.jsonl; {RUN}/gpu.csv; {R}/MANIFEST.sha256")
    dataset("flash1", f1, "reports/flash-1/review/out/rule_gains.json; runs/flash-1/trainer/replay/stock and pilot")
    dataset("trainset", train_rows, f"{R}/rollouts/train")
    dataset("tenfold", data["tenfold"], f"{rep}; {src}; runs/flash-1/mesh/summary.json; the hours and price of recording "
            "from reports/flash-1/training-review.md, section 3.2")
    print(f"wrote {OUT / 'data.json'} and {len(list((OUT / 'page/data').glob('*.json')))} datasets: "
          f"{len(configs)} configurations, {len(arms)} replays against stock, chosen {best}")


if __name__ == "__main__":
    main()
