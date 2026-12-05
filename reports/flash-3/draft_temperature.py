"""Rule C with a sampling temperature of the draft's own, on flash-1's eval rollouts.

    uv run python reports/flash-3/draft_temperature.py        # writes reports/flash-3/draft_temperature.json

Under rule C draft and target draw on shared noise, each from its own served distribution. Replay gives the draft the
target's temperature, or under its rule C@r that times r. Here the draft's is swept from 0 to 1 while the target's
stays the rollout's (1.0, or 0.7 under card-instruct, so r is the draft's over that): at 0 the draft
puts all its mass on its top token and rule C is rule A (checked below), so one sweep spans both rules. For the stock
draft and flash-2's lk-served and chosen checkpoints; it runs each once over the rollouts (about 12 minutes each on this Mac) and
keeps the draft's top 20 per position in runs/flash-3/local/, so a second run only recomputes the acceptances.
"""
import json
from pathlib import Path

import numpy as np

from draftkit import replay, sampler, shards

ROLLOUTS = "runs/flash-1/teacher/rollouts"
DRAFTS = {"stock": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
          "lk-served": ("runs/flash-2/trainer/train/lk-served/ckpt-000950", None),
          "standard": ("runs/flash-2/trainer/train/mix-lr2e-06/ckpt-000475", None)}  # flash-2's chosen checkpoint
TEMPS = [0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def tau(accs, gammas=(4, 8)):
    """Tokens per pass of a set of rollouts from their per-position acceptances, as replay.dp and replay.run do."""
    n = np.array([len(a) for a in accs])
    A = np.zeros((len(accs), n.max()))
    for i, a in enumerate(accs):
        A[i, :len(a)] = a
    P, _ = replay.passes(A, n)
    return {g: float(np.maximum(n - 1, 0).sum() / P[:, g - 1].sum()) for g in gammas}


def main():
    prof = replay.profiles("configs/prompts.yaml")
    rows = [r for r in shards.load(shards.paths(ROLLOUTS, ["eval"]))
            if prof[r["profile"]]["temperature"] > 0 and len(r["gen_ids"]) >= 2]
    k = max(p["top_k"] for p in prof.values())
    out = []
    for name, (path, rev) in DRAFTS.items():
        cache = Path(f"runs/flash-3/local/draft_topk-{name}.npz")
        if cache.exists():
            z = np.load(cache)
            cut = np.cumsum([len(r["gen_ids"]) for r in rows])[:-1]
            q = list(zip(np.split(z["ids"], cut), np.split(z["lg"], cut)))
        else:
            model = replay.load_draft(path, rev)
            q = replay.draft_topk(model, rows, k)
            del model
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, ids=np.concatenate([a for a, _ in q]), lg=np.concatenate([b for _, b in q]))
        acc, off, n_pos = {t: [] for t in TEMPS}, 0, 0
        for r, (qid, qlg) in zip(rows, q):
            s = prof[r["profile"]]
            pid, plg = sampler.order(r["top_ids"], r["top_logp"])
            args = pid, plg, qid, qlg, r["gen_ids"], s["top_k"], s["temperature"], s["top_p"]
            for t in TEMPS:  # replay's rule C@r names the draft's temperature as a ratio r of the rollout's
                acc[t].append(replay.accept(f"C@{t / s['temperature']}", *args))
            a = replay.accept("A", *args)
            off, n_pos = off + int((np.abs(acc[0][-1] - a) > 1e-9).sum()), n_pos + len(a)
        # a draft temperature of 0 is rule A, but for float rounding and the positions whose written token this
        # sampler could not have drawn (rule C scores those 0, rule A reads only the draft's top token)
        print(f"{name}: rule C at 0 differs from rule A at {off} of {n_pos} positions", flush=True)
        assert off < 0.005 * n_pos, "a draft temperature of 0 must be rule A"
        for split in ("eval",):
            for p in ("mesh-default", "thinking", "card-instruct"):
                idx = [i for i, r in enumerate(rows) if r["split"] == split and r["profile"] == p]
                for t in TEMPS:
                    tg = tau([acc[t][i] for i in idx])
                    out.append({"draft": name, "split": split, "profile": p, "draft_temperature": t, "rollouts": len(idx),
                                "tau4": round(tg[4], 4), "tau8": round(tg[8], 4)})
                best = max((x for x in out[-len(TEMPS):]), key=lambda x: x["tau4"])
                print(f"{name:9s} {split:8s} {p:13s} " + "  ".join(f"{x['draft_temperature']:g}: {x['tau4']:.3f}"
                      for x in out[-len(TEMPS):]) + f"   best at {best['draft_temperature']:g}", flush=True)
    Path("reports/flash-3/draft_temperature.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
