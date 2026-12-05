"""The readings the three pilots' analyses did not make, from the raw replays (the SSD connected):
    uv run python reports/comparison/readings.py     # writes reports/comparison/readings.json, about two minutes

- flash-1's eval read one way for all three drafts: draft-1 on the half that chose no checkpoint, draft-3 on all of
  it, and the step from one draft to the next on both readings;
- draft-3 over draft-1 on the same rollouts;
- draft-1 over flash-3's held-out sets, with rule C at a temperature of its own, and as the files the kit exports:
  the replays of replays.sh, in runs/comparison/replay;
- rule C with draft-2 on flash-1's thinking text, at the temperatures chosen on the new eval's selecting half.

A replay is read with the functions of reports/flash-3/analysis.py, so a gain, its interval, the selecting rollouts
and the temperatures of rule C are that script's. compare.py puts these beside the pilots' own figures. A part whose
replays are not there yet is left out.
"""
import contextlib
import functools
import importlib.util
import io
import json
from pathlib import Path

from draftkit import project

OUT = Path(__file__).parent
spec = importlib.util.spec_from_file_location("flash3", OUT.parent / "flash-3/analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

F1, F2 = Path("runs/flash-1/trainer/replay"), Path("runs/flash-2/trainer/replay")  # each pilot's own replays, on its trainer
L, C = Path("runs/flash-3/local/replay"), Path("runs/comparison/replay")  # flash-3's and this comparison's, on this Mac
T = next(Path("runs/flash-3").glob("trainer*/replay/a1-lk-ema-old")).parent  # the trainer that replayed the final draft
MESH = "runs/flash-1/mesh"
NEW = {"test": ("test",), "eval_checking": ("eval",), "transfer": ("transfer",), "held": ("test", "eval")}
OLD = {"eval_checking": ("eval",), "transfer": ("transfer",)}
FILES = ("Q4_K_M-mix", "Q8_0", "float32")


@functools.cache
def read(d):
    return A.read(d)


def have(*dirs):
    return all((d / "accept.parquet").exists() for d in dirs)


def slim(v, sources=False):
    """What compare.py uses of versus(): the primary score, each profile, rule C, and the kinds of text if asked."""
    return {k: v[k] for k in ("primary", "profiles", "rule_c") + (("sources",) if sources else ())}


def old():
    """Flash-1's sets. Draft-1 and draft-2 from their own pilots' replays, draft-3 from flash-3's trainer, each over
    the stock draft replayed beside it; `all` reads every eval rollout, `checking` the 398 that chose no checkpoint."""
    (S1, m1), (S3, meta) = read(F1 / "stock"), read(T / "stock-old")
    P1, D2, D2mac, D3 = (read(d)[0] for d in (F1 / "pilot", F2 / "lk-served", L / "lk-served-f32-old", T / "a1-lk-ema-old"))
    sel = A.old_selecting(meta)
    assert len(sel) == 800 and sel == A.old_selecting(m1)  # flash-1's replay lists the rollouts in the same order
    v = lambda S, D, split, chose=sel: slim(A.versus(S, D, meta, chose, (split,)))
    both = lambda S, D: {"eval_all": v(S, D, "eval", set()), "eval_checking": v(S, D, "eval"), "transfer": v(S, D, "transfer")}
    out = {"d1": both(S1, P1), "d3": both(S3, D3), "d2_over_d1": both(P1, D2), "d3_over_d2": both(D2mac, D3),
           "d3_over_d1": both(P1, D3)}
    if have(C / "draft1-f32-old"):  # draft-1 as this Mac replayed it for rule C, in float32: a second reading of d1
        out["d1_mac"] = both(read(L / "stock-f32-old")[0], read(C / "draft1-f32-old")[0])
    return out


def new():
    """Flash-3's sets: draft-1 over the stock draft, and draft-2 and draft-3 over draft-1. Draft-1, draft-2 and the
    stock draft were replayed on this Mac, draft-3 on its trainer."""
    S, meta = read(L / "stock-new")
    sel = A.new_selecting(meta)
    D1, D2, D3 = (read(d)[0] for d in (C / "draft1-new", L / "lk-served-new", T / "a1-lk-ema-new"))
    v = lambda a, b: {k: slim(A.versus(a, b, meta, sel, s), sources=k == "held") for k, s in NEW.items()}
    return {"d1": v(S, D1), "d2_over_d1": v(D1, D2), "d3_over_d1": v(D1, D3)}


def rule_old(picks):
    """Rule C on flash-1's sets, a draft at its best temperature. Flash-1's selection rollouts hold no thinking text,
    so there a draft takes the temperatures chosen on the new eval's selecting half (picks), as flash-3's draft did."""
    S, meta = read(L / "stock-f32-old")
    sel = A.old_selecting(meta)
    return {d: {k: slim(A.versus(S, read(path)[0], meta, sel, s, picks[d])) for k, s in OLD.items()}
            for d, path in (("d1", C / "draft1-f32-old"), ("d2", L / "lk-served-f32-old")) if have(path)}


def files():
    """Draft-1's files through llama.cpp, as flash-3 read the other drafts': over the file the mesh loads today and
    over the stock draft's file of the same kind. Float32 is the weights in PyTorch."""
    out = {}
    for sets, f32, selecting, splits in (("old", "f32-old", A.old_selecting, ("eval", "transfer")), ("test", "new", A.new_selecting, ("test",))):
        today, meta = read(L / f"stock-bartowski-{sets}")
        sel = selecting(meta)
        for q in FILES:
            d1, stock = (base / (f"{m}-{f32}" if q == "float32" else f"{m}-{q}-{sets}") for base, m in ((C, "draft1"), (L, "stock")))
            if have(d1):
                for split in splits:
                    out[f"{q}.{'test' if sets == 'test' else 'old_' + split}"] = {
                        "vs_today": slim(A.versus(today, read(d1)[0], meta, sel, (split,))),
                        "like": slim(A.versus(read(stock)[0], read(d1)[0], meta, sel, (split,)))}
    return out


def ring():
    """Speed against no draft on flash-1's ring times (draftkit.project) for what the pilots did not project: draft-1's
    files, and float weights on the new test set and, for draft-3, on flash-1's eval. The mean of greedy text under G
    and the default sampler under A, each at its best draft length."""
    def best(replays, split, out):
        if not any(project.taus(f, split) for f in Path(replays).glob("*/tau.csv")):
            return {}  # no replay there holds this split yet, and project() has no table to write
        with contextlib.redirect_stdout(io.StringIO()):
            return project.project(replays, MESH, split=split, out=Path("runs/comparison") / out)["best"]

    def mean(b, arm):
        two = [b.get(f"{arm} {p}/{r}") for p, r in A.PRIMARY]
        return {"speed": round(sum(x["speed"] for x in two) / 2, 3), "tokens_per_s": round(sum(x["tokens_per_s"] for x in two) / 2, 2),
                "gamma": [x["gamma"] for x in two]} if all(two) else None
    own = {s: best(C, split, f"ring-{s}") for s, split in (("old_eval_all", "eval"), ("test", "test"))}
    mac, trainer = best(L, "test", "ring-mac-test"), {s: best(T, split, f"ring-trainer-{s}") for s, split in (("old_eval_all", "eval"), ("test", "test"))}
    rows = {"stock.float.test": mean(mac, "stock-new"), "draft2.float.test": mean(mac, "lk-served-new"),
            "draft3.float.test": mean(trainer["test"], "a1-lk-ema-new"), "draft3.float.old_eval_all": mean(trainer["old_eval_all"], "a1-lk-ema-old")}
    for s, tail in (("old_eval_all", "old"), ("test", "test")):
        for key, arm in (("float", "draft1-f32-old" if tail == "old" else "draft1-new"), ("q4", f"draft1-Q4_K_M-mix-{tail}"), ("q8", f"draft1-Q8_0-{tail}")):
            rows[f"draft1.{key}.{s}"] = mean(own.get(s, {}), arm)
    return {k: v for k, v in rows.items() if v}


def main():
    f3 = json.loads((OUT.parent / "flash-3/data.json").read_text())
    data = {"old": old()}
    if have(C / "draft1-new"):
        data["new"] = new()
        picks = {"d1": {p: c["rules"] for p, c in data["new"]["d1"]["test"]["rule_c"].items()},
                 "d2": {p: c["rules"] for p, c in f3["baselines"]["lk-served"]["test"]["rule_c"].items()}}
        data["rule_old"] = rule_old(picks)
    data["files"], data["ring"] = files(), ring()
    (OUT / "readings.json").write_text(json.dumps(data, indent=1) + "\n")

    pm = lambda g: f"{g['gain_pct']:+.3f} [{g['lo_pct']:+.3f}, {g['hi_pct']:+.3f}] n={g['rollouts']}"
    for part in ("old", "new"):
        for name, by in data.get(part, {}).items():
            for k, v in by.items():
                print(f"{part:4s} {name:12s} {k:14s} G/A {pm(v['primary'])}   thinking A {pm(v['profiles']['thinking'])}")
    for d, by in data.get("rule_old", {}).items():
        for k, v in by.items():
            print(f"rule {d} {k:14s} " + "  ".join(f"{p}: together {c['together_pct']:+.3f} at {c['tuned_at']:g}" for p, c in v["rule_c"].items()))
    for k, v in data["files"].items():
        print(f"file {k:24s} over today's {pm(v['vs_today']['primary'])}   like for like {pm(v['like']['primary'])}")
    for k, v in data["ring"].items():
        print(f"ring {k:26s} {v['speed']:.3f}x  {v['tokens_per_s']:.2f} tokens/s  gamma {v['gamma']}")


if __name__ == "__main__":
    main()
