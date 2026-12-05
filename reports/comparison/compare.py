"""The stock draft, draft-1, draft-2 and draft-3 side by side:
    uv run python reports/comparison/compare.py     # writes page/data/*.json and prints the tables of report.md

draft-1 is flash-1's chosen checkpoint (mix-lr1e-05/ckpt-000120), draft-2 flash-2's lk-served/ckpt-000950 and draft-3
flash-3's final draft (arm 1, averaged weights). A figure a pilot's own analysis worked out is a cell of
reports/flash-2/data.json (which holds flash-1's replays too), reports/flash-3/data.json, flash-3's page datasets for
the files and the ring, or flash-1's report. What no pilot read is a cell of readings.json, which readings.py makes
from the raw replays (the SSD connected); this script needs neither the SSD nor a replay. A gain is tokens per pass
at 4 drafted tokens over the stock draft on the same rollouts, with the 95% interval its analysis gave it; a row holds
drafts read on the same rollouts.
"""
import json
import re
from pathlib import Path

OUT = Path(__file__).parent
R = OUT.parent
F2 = json.loads((R / "flash-2/data.json").read_text())
F3 = json.loads((R / "flash-3/data.json").read_text())
RD = json.loads((OUT / "readings.json").read_text())
F1_REPORT = (R / "flash-1/report.md").read_text()
page3 = lambda name: {r["key"]: r for r in json.loads((R / f"flash-3/page/data/{name}.json").read_text())["rows"]}

D3 = F3["arms"][F3["final"]["arm"]]["ema"]  # draft-3 over stock, on the trainer: {"new": {...}, "old": {...}}
D2_NEW = F3["baselines"]["lk-served"]  # draft-2 over stock on flash-3's sets
D2_OLD = {k: v["float32"]["tuned_vs_stock"] for k, v in F3["gguf"]["old"].items()}  # and on flash-1's: eval is its checking half
STEP3 = F3["pairs"]["flash2"]  # draft-3 over draft-2
OLD_SIX = ("ultrachat", "oasst2", "dolly", "magicoder", "gsm8k", "aya")
SETS = {"old_transfer": "Flash-1's transfer set", "old_eval_all": "Flash-1's eval, all of it",
        "old_eval": "Flash-1's eval, checking half", "test": "New test set", "new_eval": "New eval, checking half",
        "new_transfer": "New transfer set"}
F3_SPLIT = {"old_transfer": ("old", "transfer"), "old_eval": ("old", "eval_checking"), "test": ("new", "test"),
            "new_eval": ("new", "eval_checking"), "new_transfer": ("new", "transfer")}
MEASURES = {"primary": "Rules G and A", "greedy": "Greedy text, rule G", "default": "Default sampler, rule A",
            "card": "Card sampler, rule A", "thinking": "Thinking text, rule A"}
PROFILE = {"greedy": "greedy", "default": "mesh-default", "card": "card-instruct", "thinking": "thinking"}
UNCHOSEN = ("card", "thinking")  # no checkpoint was ever chosen on these rollouts: on eval they are all in the checking half
STEPS = {"d1": "Draft-1 over the stock draft", "d2": "Draft-2 over draft-1", "d3": "Draft-3 over draft-2",
         "d31": "Draft-3 over draft-1"}
DRAFTS = {"stock": "Stock draft", "today": "Stock draft", "draft1": "Draft-1", "draft2": "Draft-2", "draft3": "Draft-3"}
FORMS = {"float": "Float weights", "today": "Today's file", "q4": "Q4_K_M, the kit's export", "q8": "Q8_0, if its step costs a 4-bit step"}


def f1(split, profile, rule="A"):
    """Draft-1 over the stock draft, both replayed in run flash-1."""
    return next(r for r in F2["flash1"] if (r["split"], r["profile"], r["rule"]) == (split, profile, rule))


def f2(table, split, rule="A", **kw):
    """A row of flash-2's own replays of draft-2: 'primary', 'gains' (by profile) or 'versus' (over draft-1)."""
    kw = {"arm": "lk-served", "split": split, "rule": rule, **kw}
    return next(r for r in F2[table] if all(r[k] == v for k, v in kw.items()))


def rd(*path):
    """A cell of readings.json; None where its replay has not been made."""
    v = RD
    for k in path:
        v = v.get(k) if isinstance(v, dict) else None
    return v


def of(v, m):
    return v and (v["primary"] if m == "primary" else v["profiles"].get(PROFILE[m]))


def tri(g, n):
    """A gain and its interval as three columns, to four places: flash-2's file holds them unrounded, and a figure
    must print to two places as its own report printed it."""
    if not g:
        return {n: None, n + "_lo": None, n + "_hi": None}
    x = [g.get("gain_pct", g.get("difference_pct")), g["lo_pct"], g["hi_pct"]]
    assert all(f"{round(v, 4):.2f}" == f"{v:.2f}" for v in x), x
    return dict(zip((n, n + "_lo", n + "_hi"), (round(v, 4) for v in x)))


def gains():
    """Each trained draft over the stock draft: a row for each set and measure, the three drafts side by side. On
    flash-1's sets draft-1 is read from flash-1's own replays; on all of flash-1's eval draft-2 from flash-2's."""
    rows = []
    for s in SETS:
        for m in MEASURES:
            rule, prof = "G" if m == "greedy" else "A", "primary" if m == "primary" else PROFILE[m]
            if s == "old_eval_all":  # card and thinking text are under old_eval: they chose nothing, so the two are one
                g = [None, None, None] if m in UNCHOSEN else \
                    [f1("eval", prof, rule), f2("primary", "eval") if m == "primary" else f2("gains", "eval", rule, profile=prof),
                     of(rd("old", "d3", "eval_all"), m)]
            else:
                sets, split = F3_SPLIT[s]
                first = f1("transfer", prof, rule) if s == "old_transfer" else f1("eval", prof, rule) if s == "old_eval" and m in UNCHOSEN \
                    else of(rd("old", "d1", split) if sets == "old" else rd("new", "d1", split), m)
                second = D2_NEW[split] if sets == "new" else D2_OLD[split.split("_")[0]]
                g = [first, of(second, m), of(D3[sets][split], m)]
            have = [x for x in g if x]
            if not have:
                continue
            assert len({x["rollouts"] for x in have}) == 1, (s, m)  # the drafts of a row share their rollouts
            assert max(x["stock"] for x in have) / min(x["stock"] for x in have) < 1.001, (s, m)  # and the stock replays agree
            rows.append({"key": f"{s}.{m}", "set": s, "set_name": SETS[s], "measure": m, "measure_name": MEASURES[m],
                         "rollouts": have[0]["rollouts"], "stock_tau": round(have[-1]["stock"], 3),
                         **tri(g[0], "d1"), **tri(g[1], "d2"), **tri(g[2], "d3")})
    return rows


def steps():
    """One draft over another on the same rollouts: each step from a draft to the next, and draft-3 over draft-1."""
    pair = lambda v: v and (v["primary"], v["profiles"]["thinking"])
    v1 = lambda split, **kw: f2("versus", split, against="flash-1 pilot", **kw)
    cell = {("d1", "old_transfer"): (f1("transfer", "primary"), f1("transfer", "thinking")),
            ("d1", "old_eval_all"): (f1("eval", "primary"), f1("eval", "thinking")),
            ("d1", "old_eval"): pair(rd("old", "d1", "eval_checking")),
            ("d2", "old_transfer"): (v1("transfer"), of(rd("old", "d2_over_d1", "transfer"), "thinking")),
            ("d2", "old_eval_all"): (v1("eval"), v1("eval-thinking")),
            ("d2", "old_eval"): pair(rd("old", "d2_over_d1", "eval_checking")),
            ("d3", "old_eval_all"): pair(rd("old", "d3_over_d2", "eval_all")),
            ("d31", "old_transfer"): pair(rd("old", "d3_over_d1", "transfer")),
            ("d31", "old_eval_all"): pair(rd("old", "d3_over_d1", "eval_all")),
            ("d31", "old_eval"): pair(rd("old", "d3_over_d1", "eval_checking"))}
    for s, (sets, split) in F3_SPLIT.items():
        cell["d3", s] = pair(STEP3[sets][split])
        if sets == "new":
            cell |= {(step, s): pair(rd("new", name, split)) for step, name in (("d1", "d1"), ("d2", "d2_over_d1"), ("d31", "d3_over_d1"))}
    return [{"key": f"{step}.{s}", "step": step, "step_name": STEPS[step], "set": s, "set_name": SETS[s], "rollouts": g["rollouts"],
             **tri(g, "gain"), **tri(think, "thinking"), "thinking_rollouts": think and think["rollouts"]}
            for step in STEPS for s in SETS for g, think in [cell.get((step, s)) or (None, None)] if g]


def kinds():
    """By kind of text, on the new test set and the checking half of the new eval together."""
    d1, d2, d3, step = rd("new", "d1", "held", "sources") or {}, D2_NEW["held"]["sources"], D3["new"]["held"]["sources"], STEP3["new"]["held"]["sources"]
    return [{"key": src, "source": src, "group": "old six" if src in OLD_SIX else "new kind", "rollouts": d3[src]["rollouts"],
             "stock_tau": round(d3[src]["stock"], 3), **tri(d1.get(src), "d1"), **tri(d2[src], "d2"), **tri(d3[src], "d3"),
             **tri(step[src], "step")} for src in d3]


def files():
    """Each draft as a file through llama.cpp, over the file the mesh loads today; `like` is over the stock draft's
    file of the same kind. Draft-1's files are the replays of replays.sh, the others flash-3's. bf16 files are left
    out: flash-3 read them within 0.03% of the float32 weights for every draft, and draft-1's was not replayed."""
    by, names = page3("files"), {"Q4_K_M-mix": "Q4_K_M, the kit's export", "Q8_0": "Q8_0", "float32": "Float32 weights, in PyTorch"}
    rows = []
    for q, name in names.items():
        for s in ("test", "old_eval", "old_transfer"):
            r = {d: by.get(f"{m}.{q}.{s}") for d, m in (("stock", "stock"), ("d2", "lk-served"), ("d3", "final"))}
            col = lambda d, f, n: {n + x: r[d] and r[d][f + x] for x in ("", "_lo", "_hi")}
            own = rd("files", f"{q}.{s}")
            rows.append({"key": f"{q}.{s}", "file": q, "file_name": name, "mb": r["d3"]["mb"], "set": s, "set_name": SETS[s],
                         "rollouts": r["d3"]["rollouts"], **col("stock", "gain", "stock"), **tri(of(own and own["vs_today"], "primary"), "d1"),
                         **col("d2", "gain", "d2"), **col("d3", "gain", "d3"), **tri(of(own and own["like"], "primary"), "d1_like"),
                         **col("d2", "like", "d2_like"), **col("d3", "like", "d3_like"), "stock_thinking": r["stock"]["thinking"],
                         "d1_thinking": own and of(own["vs_today"], "thinking")["gain_pct"],
                         "d2_thinking": r["d2"]["thinking"], "d3_thinking": r["d3"]["thinking"]})
    return rows


def rule():
    """Rule C against today's mesh, which is the stock draft under rule A, each draft drawn at its best temperature:
    chosen on the selecting rollouts and read on the others. `_a` is the draft alone under rule A on the same
    rollouts. The _t1 columns are flash-1's and flash-2's own replays, which drew the draft at the target's
    temperature."""
    cols = ("alone", "stock_at", "d1_a", "d2_a", "d3_a", "d1", "d2", "d3", "d1_at", "d2_at", "d3_at", "alone_t1", "d1_t1", "d2_t1")
    names, rows = {"default": "Default sampler", "thinking": "Thinking text"}, []
    for s, (sets, split) in F3_SPLIT.items():
        for p in names:
            v = {"d1": rd("new", "d1", split) if sets == "new" else rd("rule_old", "d1", split),
                 "d2": D2_NEW[split] if sets == "new" else rd("rule_old", "d2", split) or D2_OLD[split.split("_")[0]], "d3": D3[sets][split]}
            row = {"key": f"{s}.{p}", "set": s, "set_name": SETS[s], "profile": p, "profile_name": names[p], **dict.fromkeys(cols)}
            for d, x in v.items():
                c = x and x["rule_c"].get(PROFILE[p])
                if c and c["rules"][1] != "A":  # a replay without a temperature of its own for this text has nothing to give
                    row |= {d: c["together_pct"], d + "_at": c["tuned_at"]}
                row[d + "_a"] = x and of(x, p)["gain_pct"]
            c3 = v["d3"]["rule_c"][PROFILE[p]]
            rows.append({**row, "rollouts": c3["rollouts"], "alone": c3["rule_alone_pct"], "stock_at": c3["stock_at"]})
    for p in names:
        a, c, b = f1("eval", PROFILE[p], "A"), f1("eval", PROFILE[p], "C"), f2("gains", "eval", "C", profile=PROFILE[p])
        base = f2("gains", "eval", "A", profile=PROFILE[p])["stock"]
        over = lambda tau, stock: round(100 * (tau / stock - 1), 3)
        rows.append({"key": f"old_eval_all.{p}", "set": "old_eval_all", "set_name": SETS["old_eval_all"], "profile": p, "profile_name": names[p],
                     **dict.fromkeys(cols), "rollouts": a["rollouts"], "alone_t1": over(c["stock"], a["stock"]),
                     "d1_t1": over(c["tuned"], a["stock"]), "d2_t1": over(b["tuned"], base)})
    return rows


def ring():
    """Speed against no draft on flash-1's measured ring (a pass of 112.6 ms, a draft step of 4.38 ms): the mean of greedy
    text under G and the default sampler under A, at 4 drafted tokens. On flash-1's eval the float weights of the stock
    draft, draft-1 and draft-2 are as flash-1 and flash-2 projected them, and the files as flash-3 did; the rest is
    readings.py's."""
    best = F2["projection"]["best"]
    f1best = {k: {"tokens_per_s": float(t), "speed": float(x)} for k, t, x in
              re.findall(r"^\| (\w+ (?:greedy/G|mesh-default/A)) \| \d+ \| [\d.]+ \| ([\d.]+) \| ([\d.]+)x \|$", F1_REPORT, re.M)}
    mean = lambda b, arm, f, nd: round(sum(b[f"{arm} {p}"][f] for p in ("greedy/G", "mesh-default/A")) / 2, nd)
    assert mean(f1best, "stock", "speed", 3) == mean(best, "stock", "speed", 3)  # the two pilots project the stock draft alike
    cells = {f"{d}.float.old_eval_all": {"speed": mean(b, arm, "speed", 3), "tokens_per_s": mean(b, arm, "tokens_per_s", 2)}
             for d, b, arm in (("stock", best, "stock"), ("draft1", f1best, "pilot"), ("draft2", best, "lk-served"))}
    r3 = page3("ring")
    for s, at in (("old_eval_all", "old_eval"), ("test", "test")):
        cells |= {f"{d}.{form}.{s}": r3[f"{k}.{at}"] for d, form, k in (("today", "today", "today"), ("stock", "q4", "stock-q4"),
                  ("draft2", "q4", "flash2-q4"), ("draft3", "q4", "final-q4"), ("draft3", "q8", "final-q8"))}
    cells = {**(rd("ring") or {}), **cells}  # a pilot's own projection stands where there are two
    order = lambda key: [list(x).index(k) for x, k in zip((DRAFTS, FORMS, SETS), key.split("."))][::-1]
    return [{"key": key, "draft": d, "draft_name": DRAFTS[d], "form": FORMS[form], "set": s, "set_name": SETS[s],
             "speed": cells[key]["speed"], "tokens_per_s": cells[key]["tokens_per_s"]}
            for key in sorted(cells, key=order) for d, form, s in [key.split(".")]]


def drafts(G):
    """What each draft is, what its run cost in rented time, and the gate on both readings of flash-1's eval."""
    g = {r["key"]: r for r in G}
    m2, a = F2["machines"][0], F3["arms"][F3["final"]["arm"]]
    usd1 = float(re.search(r"^Total: \$([\d.]+)$", F1_REPORT, re.M)[1])
    usd3 = page3("machines")["all"]["by_credit"]
    rows = [{"key": "stock", "name": "Stock draft", "run": "", "checkpoint": "Qwen3.5-0.8B as published"},
            {"key": "draft1", "name": "Draft-1", "run": "flash-1", "made": "2026-11-27", "checkpoint": "mix-lr1e-05/ckpt-000120",
             "train_tokens": 2139524, "kinds": 6, "loss": "mix: half KL, half total variation", "lr": 1e-5, "steps": 120, "passes": 2,
             "positions_a_step": 35600, "embedding": "trained", "weights": "bf16", "run_usd": usd1, "run_what": "teacher, ring and trainer"},
            {"key": "draft2", "name": "Draft-2", "run": "flash-2", "made": "2026-11-29", "checkpoint": "lk-served/ckpt-000950",
             "train_tokens": 2139524, "kinds": 6, "loss": "lk-served", "lr": 2e-6, "steps": 950, "passes": 2, "positions_a_step": 4483,
             "embedding": "frozen", "weights": "float32", "run_usd": round(m2["cost"], 2), "run_what": "one trainer for 14 configurations; nothing recorded"},
            {"key": "draft3", "name": "Draft-3", "run": "flash-3", "made": "2026-12-04", "checkpoint": "a1-lk, averaged weights",
             "train_tokens": a["tokens"], "kinds": 24, "loss": "lk-served", "lr": a["lr"], "steps": a["steps"], "passes": 1,
             "positions_a_step": 4400, "embedding": "frozen", "weights": "float32, averaged", "run_usd": usd3, "run_what": "teacher and two trainers for eight arms"}]
    for r, d in zip(rows[1:], ("d1", "d2", "d3")):
        r |= {"g3a_eval_all": g["old_eval_all.primary"][d], "g3a_eval": g["old_eval.primary"][d], "g3a_transfer": g["old_transfer.primary"][d],
              "g3a_asks": "+10% and +5%"}
        r["g3a"] = "holds" if min(r["g3a_eval_all"] or 0, r["g3a_eval"] or 0) >= 10 and r["g3a_transfer"] >= 5 else "fails"
    return rows


def dataset(name, rows, inputs):
    """A dataset of the page (Flash Drafts Compared): its rows, every row with every column, and as meta this script
    and what it read."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    meta = [{"label": "reports/comparison/compare.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}]
    (OUT / "page/data").mkdir(parents=True, exist_ok=True)
    (OUT / f"page/data/{name}.json").write_text(json.dumps({"rows": [{k: r.get(k) for k in keys} for r in rows], "meta": meta}, allow_nan=False))
    return rows


num = lambda x: f"{abs(x):.2f}" if round(abs(x), 2) == 0 else f"{'−' if x < 0 else '+'}{abs(x):.2f}"
pct = lambda x: "" if x is None else num(x) + "%"
pm = lambda r, n: "" if r[n] is None else f"{pct(r[n])} [{num(r[n + '_lo']).lstrip('+')}, {num(r[n + '_hi']).lstrip('+')}]"


def fill(tables):
    """Write each table between its markers in report.md, <!-- name --> and <!-- /name -->: the report's words are
    written by hand, its tables here."""
    path = OUT / "report.md"
    s = path.read_text()
    for name, (head, rows) in tables.items():
        a, b = f"<!-- {name} -->", f"<!-- /{name} -->"
        assert s.count(a) == 1 and s.count(b) == 1, name
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)]
        s = s[:s.index(a) + len(a)] + "\n" + "\n".join(lines) + "\n" + s[s.index(b):]
    path.write_text(s)


def main():
    F2S, F3S = "reports/flash-2/data.json (flash-2's replays, and flash-1's)", "reports/flash-3/data.json"
    RDS = "reports/comparison/readings.json (readings.py, from the raw replays: flash-1's eval read both ways, draft-1 on flash-3's sets and as files)"
    G = dataset("gains", gains(), f"{F2S}: flash1, primary, gains; {F3S}: arms.<final>.ema, baselines.lk-served, gguf.old.*.float32.tuned_vs_stock; {RDS}")
    S = dataset("steps", steps(), f"{F2S}: flash1, versus (lk-served against the flash-1 pilot); {F3S}: pairs.flash2; {RDS}")
    K = dataset("kinds", kinds(), f"{F3S}: the sources of baselines.lk-served.held, arms.<final>.ema.new.held and pairs.flash2.new.held; {RDS}")
    FI = dataset("files", files(), f"reports/flash-3/page/data/files.json (each GGUF file through llama.cpp, against bartowski's Q4_K_M of the stock draft); {RDS}")
    RU = dataset("rule", rule(), f"{F3S}: the rule_c of the same replays as gains; {F2S}: flash1 and gains under rules A and C; {RDS}")
    RI = dataset("ring", ring(), f"reports/flash-2/data.json: projection.best; reports/flash-1/report.md, 'Level 3'; reports/flash-3/page/data/ring.json; {RDS}")
    D = dataset("drafts", drafts(G), "reports/flash-1/report.md (cost), reports/flash-2/data.json: machines, reports/flash-3/data.json: arms.<final>, "
                                     "reports/flash-3/page/data/machines.json (cost by the account's credit); the gate from gains")

    low = lambda name: name if name[0] == "Q" else name[0].lower() + name[1:]  # a set or a draft mid-sentence; not Q4_K_M
    three = lambda r, f="{}", show=pm: [show(r, f.format(d)) if r[f.format(d)] is not None else "not read" for d in ("d1", "d2", "d3")]
    drafts3 = ["draft-1", "draft-2", "draft-3"]
    by_set = lambda m: [[low(r["set_name"]), f"{r['rollouts']:,}", f"{r['stock_tau']:.3f}", *three(r)] for r in G if r["measure"] == m]
    one = lambda r, n: pct(r[n])
    fill({
        "gains": (["set", "rollouts", "stock", *drafts3], by_set("primary")),
        "profiles": (["set", "", "rollouts", "stock", *drafts3],
                     [[low(r["set_name"]), low(r["measure_name"]), r["rollouts"], f"{r['stock_tau']:.3f}", *three(r)]
                      for s in ("test", "old_transfer") for r in G if r["set"] == s and r["measure"] != "primary"]),
        "thinking": (["set", "rollouts", "stock", *drafts3], by_set("thinking")),
        "steps": (["one draft over another", "read on", "rollouts", "rules G and A", "thinking text, rule A"],
                  [[low(r["step_name"]), low(r["set_name"]), f"{r['rollouts']:,}", pm(r, "gain"), pm(r, "thinking")] for r in S]),
        "kinds": (["kind", "rollouts", "stock", *drafts3, "draft-3 over draft-2"],
                  [[f"`{r['source']}`" + (" (all three)" if r["group"] == "old six" else ""), r["rollouts"], f"{r['stock_tau']:.2f}", *three(r, show=one), pm(r, "step")]
                   for r in sorted(K, key=lambda r: (r["group"] == "old six", -r["step"]))]),
        "files": (["file", "MB", "set", "stock", *drafts3],
                  [[low(r["file_name"]), r["mb"] or "", low(r["set_name"]), pm(r, "stock"), *three(r)] for r in FI]),
        "files_like": (["file", "set", *(f"{d}, like for like" for d in drafts3), *(f"{d}, thinking text" for d in drafts3)],
                       [[low(r["file_name"]), low(r["set_name"]), *three(r, "{}_like", one), *three(r, "{}_thinking", one)] for r in FI]),
        "rule": (["set", "text", "the rule alone, stock draft", *(f"{d} alone, rule A" for d in drafts3), *(f"{d} and the rule" for d in drafts3)],
                 [[low(r["set_name"]), low(r["profile_name"]), pct(r["alone"]), *three(r, "{}_a", one), *three(r, show=one)] for r in RU if r["alone"] is not None]),
        "rule_at": (["set", "text", "stock draft", *drafts3],
                    [[low(r["set_name"]), low(r["profile_name"]), *(r[k] if r[k] is not None else "" for k in ("stock_at", "d1_at", "d2_at", "d3_at"))] for r in RU if r["alone"] is not None]),
        "rule_t1": (["text", "rollouts", "the rule alone, stock draft", "draft-1 and the rule", "draft-2 and the rule"],
                    [[low(r["profile_name"]), r["rollouts"], pct(r["alone_t1"]), pct(r["d1_t1"]), pct(r["d2_t1"])] for r in RU if r["alone_t1"] is not None]),
        "ring": (["draft", "as", "read on", "against no draft", "tokens a second"],
                 [[low(r["draft_name"]), low(r["form"]), low(r["set_name"]), f"{r['speed']:.3f}×", f"{r['tokens_per_s']:.2f}"] for r in RI]),
        "gate": (["", "flash-1's eval, all of it", "flash-1's eval, checking half", "flash-1's transfer set", "G3 (a): +10% and +5%", "run, rented time"],
                 [[low(r["name"]), pct(r["g3a_eval_all"]), pct(r["g3a_eval"]), pct(r["g3a_transfer"]), r["g3a"], f"${r['run_usd']:.2f}"] for r in D if r.get("g3a")]),
    })


if __name__ == "__main__":
    main()
