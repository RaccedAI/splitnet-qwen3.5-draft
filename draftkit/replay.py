"""Level 1: tokens per pass, computed exactly from text the target wrote.

The draft runs once over each recorded rollout (prompt + text), which gives its distribution at every position of the
target's text. A proposal only counts while every proposal before it matched, and then the draft's context is that
text, so with the target's recorded top 40 this gives per position the probability that the proposal is accepted
under each rule (accept), and from those the passes a speculative run needs (passes).

Rules (temp > 0 texts get A, B, C; greedy texts get G, which B and C equal there):
  G, A  the draft's top token against the token the target wrote; exact
  B     the draft's own Pick with the head's (seed, step); exact in expectation
  C     both draw by a race on shared noise; exact in expectation
  C@r   rule C with the draft drawing at r times the rollout's temperature and the target at the rollout's. C@1 is
        C; at C@0 the draft's whole mass is on its top token, which is A. run writes C_AT; a checkpoint's score in
        training asks for none

A draft that is a .gguf file is run by llama.cpp instead (gguf_topk): the file the mesh would load, quantised or not.
"""
import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from . import sampler, shards

GMAX = 16
PAD = 248044
C_AT = ["C@0.3", "C@0.4", "C@0.5", "C@0.6", "C@0.7", "C@0.8"]  # drafts so far are best at 0.4 to 0.7 of the temperature


def accept(rule, pid, plg, qid, qlg, y, k, temp, top_p):
    """P(the draft's proposal at a position is accepted), per row. pid, plg [N, >=k]: the target's candidates and log-
    probs in TopK order; qid, qlg: the draft's; y [N]: the token the target wrote there. Both draw at temp, the
    rollout's, unless the rule names a ratio of it for the draft ("C@0.5")."""
    if rule in ("G", "A"):
        return (qid[:, 0] == y).astype(np.float64)
    pid, qid = pid[:, :k], qid[:, :k]
    ratio = float(rule.partition("@")[2] or 1)
    pp, qq = sampler.dist(plg, k, temp, top_p), sampler.dist(qlg, k, temp * ratio, top_p)
    at_p, at_q = pid == y[:, None], qid == y[:, None]
    py, qy = (pp * at_p).sum(1), (qq * at_q).sum(1)
    ok = (py > 0) & (qy > 0)  # py == 0: Pick could not have drawn y (llama.cpp's sampler cut it differently)
    with np.errstate(divide="ignore", invalid="ignore"):
        if rule == "B":  # one uniform u: the target drew y for u in (lo_p, hi_p], the draft draws it in (lo_q, hi_q]
            hp, hq = (np.cumsum(pp, 1) * at_p).sum(1), (np.cumsum(qq, 1) * at_q).sum(1)
            a = np.clip(np.minimum(hp, hq) - np.maximum(hp - py, hq - qy), 0, None) / py
        else:  # C: both pick y with probability 1 / sum_j max(p_j / p_y, q_j / q_y), the target alone with p_y
            same = qid[:, None, :] == pid[:, :, None]  # [N, target candidate, draft candidate]
            q_at_p = (qq[:, None, :] * same).sum(2)
            q_out = (qq * ~same.any(1)).sum(1)
            s = np.maximum(pp / py[:, None], q_at_p / qy[:, None]).sum(1) + q_out / qy
            a = 1 / (s * py)
    return np.where(ok, np.minimum(a, 1), 0.0)


def passes(acc, n, gmax=GMAX):
    """Expected decode passes of a speculative run over each rollout, for gamma = 1..gmax, and of those the expected
    number with at least j proposals accepted. acc [B, L]: acceptance per generated position; n [B]: tokens generated.
    The prompt pass yields position 0. A pass from k (0..k known) proposes k+1..k+gamma, keeps the a leading accepted
    ones plus one drawn token and moves to k+a+1; the run ends when position n-1 is known.
    Returns P [B, gmax] and GE [B, gmax, gmax], GE[:, g-1, j-1] for j <= g."""
    B, L = acc.shape
    n = np.asarray(n)
    a = np.zeros((B, L + gmax + 2))
    a[:, :L] = acc
    a[np.arange(a.shape[1])[None, :] >= n[:, None]] = 0  # nothing past the end
    P, GE = np.zeros((B, gmax)), np.zeros((B, gmax, gmax))
    one, zero = np.ones((B, 1)), np.zeros((B, 1))
    for g in range(1, gmax + 1):
        V = np.zeros((B, L + g + 2))  # V[k]: probability that a pass starts with 0..k known
        V[:, 0] = n >= 2
        for k in range(max(int(n.max()) - 1, 0)):
            live = V[:, k] * (k <= n - 2)
            if not live.any():
                continue
            ge = np.cumprod(a[:, k + 1:k + g + 1], 1)  # P(a >= j), j = 1..g
            eq = -np.diff(np.concatenate([one, ge, zero], 1), axis=1)  # P(a = 0..g)
            V[:, k + 1:k + g + 2] += live[:, None] * eq
            P[:, g - 1] += live
            GE[:, g - 1, :g] += live[:, None] * ge
    return P, GE


def profiles(path):
    return yaml.safe_load(Path(path).read_text())["profiles"]


def rules(temp, more=()):
    return ["G"] if temp <= 0 else ["A", "B", "C", *more]


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_draft(path, revision=None, dev=None):
    """The text model of a Qwen3.5 checkpoint (a repo id or a directory), without its vision tower. In float32 on
    every device: the stock weights sit on the bf16 grid and a fine-tune moves most of them by about one step of it,
    so a tuned checkpoint loaded as bf16 is partly the stock draft again. It also makes a replay score what training
    scored."""
    if str(path).endswith(".gguf"):
        return Path(path)  # draft_topk hands it to llama.cpp
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, revision=revision, dtype=torch.float32).to(dev or device())


def gguf_topk(gguf, rollouts, k):
    """draft_topk for a GGUF: infra/gguf_topk.cpp over the same tokens, built on first use against the llama.cpp of
    $LLAMA_CPP (default /workspace/llama.cpp; its build/bin holds the shared library, as the bootstraps build it)."""
    L = Path(os.environ.get("LLAMA_CPP", "/workspace/llama.cpp")).resolve()
    exe, src = L / "build/bin/gguf-topk", Path("infra/gguf_topk.cpp")
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["c++", "-std=c++17", "-O2", src, f"-I{L}/include", f"-I{L}/ggml/include",
                        f"-L{L}/build/bin", "-lllama", f"-Wl,-rpath,{L}/build/bin", "-o", exe], check=True)
    n = k + 8  # a margin, as draft_topk's, so that sampler.order settles the ties at the k-th place
    with tempfile.TemporaryDirectory() as d:
        np.concatenate([np.concatenate([[len(r["prompt_ids"]), len(r["gen_ids"])], r["prompt_ids"], r["gen_ids"]])
                        for r in rollouts]).astype("<i4").tofile(f"{d}/in")
        subprocess.run([exe, gguf, f"{d}/in", f"{d}/out", str(n)], check=True, stderr=subprocess.DEVNULL)
        raw = np.fromfile(f"{d}/out", dtype=np.dtype([("ids", "<i4", (n,)), ("lg", "<f4", (n,))]))
    cut = np.cumsum([len(r["gen_ids"]) for r in rollouts])
    assert len(raw) == cut[-1], f"{exe} wrote {len(raw)} positions for {cut[-1]} generated tokens"
    ids, lg = sampler.order(raw["ids"].astype(np.int64), raw["lg"])
    return list(zip(np.split(ids[:, :k], cut[:-1]), np.split(lg[:, :k], cut[:-1])))


def draft_topk(model, rollouts, k, max_tokens=16384, chunk=512, each=None):
    """The draft's top k (ids and logits, TopK order) at every generated position of each rollout: [T, k] each.
    each(i, c, logits, top_ids, top_logp) is called with every chunk of logits as it exists: rollout i from its
    position c on, next to the target's recorded top K there (for a loss on held-out text)."""
    if isinstance(model, Path):
        return gguf_topk(model, rollouts, k)
    import torch
    dev = next(model.parameters()).device
    was = model.training
    model.eval()
    out = [None] * len(rollouts)
    order = sorted(range(len(rollouts)), key=lambda i: len(rollouts[i]["prompt_ids"]) + len(rollouts[i]["gen_ids"]))
    with torch.no_grad():
        W = model.get_output_embeddings().weight.float()  # logits in float32: bf16 ties too many of the top 20
        while order:
            batch, width = [], 0
            while order:  # rollouts of similar length, max_tokens with padding
                i = order[0]
                w = len(rollouts[i]["prompt_ids"]) + len(rollouts[i]["gen_ids"])
                if batch and max(width, w) * (len(batch) + 1) > max_tokens:
                    break
                batch.append(order.pop(0))
                width = max(width, w)
            x = torch.full((len(batch), width), PAD, dtype=torch.long)
            m = torch.zeros((len(batch), width), dtype=torch.long)
            for b, i in enumerate(batch):
                s = np.concatenate([rollouts[i]["prompt_ids"], rollouts[i]["gen_ids"][:-1]]).astype(np.int64)
                x[b, :len(s)], m[b, :len(s)] = torch.from_numpy(s), 1
            h = model.model(input_ids=x.to(dev), attention_mask=m.to(dev)).last_hidden_state
            for b, i in enumerate(batch):
                p, t = len(rollouts[i]["prompt_ids"]), len(rollouts[i]["gen_ids"])
                if t == 0:
                    out[i] = (np.zeros((0, k), np.int64), np.zeros((0, k), np.float32))
                    continue
                ids, vals = [], []
                for c in range(0, t, chunk):
                    lg = h[b, p - 1 + c:p - 1 + min(t, c + chunk)].float() @ W.T
                    if each:
                        each(i, c, lg, torch.tensor(rollouts[i]["top_ids"][c:c + chunk], dtype=torch.long, device=dev),
                             torch.tensor(rollouts[i]["top_logp"][c:c + chunk], device=dev))
                    v, j = lg.topk(k + 8, dim=-1)  # a margin, so ties at the k-th place go to the lower id
                    ids.append(j.cpu().numpy())
                    vals.append(v.cpu().numpy())
                ids, vals = sampler.order(np.concatenate(ids), np.concatenate(vals))
                out[i] = (ids[:, :k], vals[:, :k])
    model.train(was)
    return out


def score_parts(groups, gamma=4, rule="A"):
    """The primary score: tau(gamma) on eval, averaged over rule G on greedy and rule A on mesh-default. With rule
    "C" (or "B") mesh-default is read under that rule: what the same draft is worth to a mesh that builds it."""
    parts = {}
    for (profile, r), key in (("greedy", "G"), "greedy/G"), (("mesh-default", rule), f"mesh-default/{rule}"):
        g = groups.get((profile, r))
        if g:
            n, P = g
            parts[key] = float(n.sum() / P[:, gamma - 1].sum())
    return (sum(parts.values()) / len(parts) if parts else 0.0), parts


def acceptances(model, rollouts, prof, each=None, more=()):
    """Per rollout and rule: the acceptance of every generated position. each: see draft_topk. more: rules beyond
    A, B and C for the rollouts with a temperature above 0 (C_AT)."""
    k = max(p["top_k"] for p in prof.values())
    q = draft_topk(model, rollouts, k, each=each)
    out = []
    for r, (qid, qlg) in zip(rollouts, q):
        if len(r["gen_ids"]) < 2:  # no decode pass to draft for
            out.append({})
            continue
        s = prof[r["profile"]]
        pid, plg = sampler.order(r["top_ids"], r["top_logp"])
        y = r["gen_ids"]
        out.append({rule: accept(rule, pid, plg, qid, qlg, y, s["top_k"], s["temperature"], s["top_p"])
                    for rule in rules(s["temperature"], more)})
    return out


def dp(acc, gmax=GMAX):
    """passes() once per rule over every rollout it applies to: {rule: (rollout indices, tokens, P, GE)}. Tokens
    exclude the first, which the prompt pass yields with or without a draft."""
    out = {}
    for rule in sorted({rule for a in acc for rule in a}):
        idx = [i for i, a in enumerate(acc) if rule in a]
        n = np.array([len(acc[i][rule]) for i in idx])
        A = np.zeros((len(idx), max(n)))
        for row, i in enumerate(idx):
            A[row, :n[row]] = acc[i][rule]
        out[rule] = (idx, np.maximum(n - 1, 0), *passes(A, n, gmax))
    return out


def grouped(rollouts, d, keys):
    """dp()'s per-rollout results per (keys..., rule): {group: (tokens [n], P [n, gmax], GE [n, gmax, gmax])}."""
    out = {}
    for rule, (idx, tok, P, GE) in d.items():
        by = {}
        for row, i in enumerate(idx):
            by.setdefault(tuple(rollouts[i][k] for k in keys) + (rule,), []).append(row)
        out.update({key: (tok[rows], P[rows], GE[rows]) for key, rows in by.items()})
    return out


def boot(tok, P, reps=1000, seed=0):
    """95% interval of sum(tok) / sum(P[:, g]) for every g, resampling rollouts."""
    idx = np.random.default_rng(seed).integers(0, len(tok), (reps, len(tok)))
    t = tok[idx].sum(1)[:, None] / np.maximum(P[idx].sum(1), 1e-12)
    return np.percentile(t, 2.5, 0), np.percentile(t, 97.5, 0)


def run(draft, rollouts_dir, out, splits=("eval", "transfer"), profiles_file="configs/prompts.yaml", limit=None,
        revision=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prof = profiles(profiles_file)
    rows = shards.load(shards.paths(rollouts_dir, splits))[:limit]
    model = load_draft(draft, revision)
    acc = acceptances(model, rows, prof, more=C_AT)

    pq.write_table(pa.Table.from_pylist(
        [{"sample_id": r["sample_id"], "split": r["split"], "source": r["source"], "profile": r["profile"], "rule": rule,
          "acc": v.astype(np.float32)} for r, a in zip(rows, acc) for rule, v in a.items()]),
        out / "accept.parquet", compression="zstd")

    for r in rows:
        r["all"] = "all"
    tau_rows, pos_rows, split_groups = [], [], {}
    d = dp(acc)
    for src_key in ("all", "source"):
        groups = grouped(rows, d, ["split", src_key, "profile"])
        for (split, source, profile, rule), (tok, P, GE) in sorted(groups.items(), key=lambda kv: kv[0]):
            if source == "all":
                split_groups.setdefault(split, {})[(profile, rule)] = (tok, P)
            lo, hi = boot(tok, P)
            for g in range(1, GMAX + 1):
                tau_rows.append({"split": split, "source": source, "profile": profile, "rule": rule, "gamma": g,
                                 "rollouts": len(tok), "tokens": int(tok.sum()), "passes": round(P[:, g - 1].sum(), 3),
                                 "tau": round(tok.sum() / max(P[:, g - 1].sum(), 1e-12), 4),
                                 "lo": round(lo[g - 1], 4), "hi": round(hi[g - 1], 4)})
                ge = GE[:, g - 1, :g].sum(0)
                prev = np.concatenate([[P[:, g - 1].sum()], ge[:-1]])
                for j in range(1, g + 1):
                    pos_rows.append({"split": split, "source": source, "profile": profile, "rule": rule, "gamma": g,
                                     "j": j, "share_ge": round(ge[j - 1] / max(prev[0], 1e-12), 4),
                                     "accepted": round(ge[j - 1] / max(prev[j - 1], 1e-12), 4)})
    for name, table in (("tau.csv", tau_rows), ("positions.csv", pos_rows)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    scores = {split: dict(zip(("score", "parts"), score_parts(g))) for split, g in split_groups.items()}
    (out / "score.json").write_text(json.dumps({"draft": str(draft), **scores}, indent=1))
    print(f"replay of {draft}: {len(rows)} rollouts, primary score tau(4): {json.dumps(scores)}")
    return scores
