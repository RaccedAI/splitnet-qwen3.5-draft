"""Held-out loss, top-1 agreement, top-k coverage, calibration and acceptance under rules G/A, B and C of a draft, on eval
rollouts the sweep never selected on (N per profile, fixed seed). Run from the repository root.
usage: heldout_eval.py OUT_DIR N_PER_PROFILE name=spec ...
  spec: stock | a checkpoint dir under runs/flash-1/trainer/train | mix:a*X+b*Y (stock plus weighted deltas of checkpoints)
        optionally followed by |emb=stock (stock embedding table), |emb=seen (embedding delta only on rows of tokens the
        training data read or wrote) or |body=stock (embedding delta only)
  OUT_DIR whose name contains "transfer" evaluates the transfer split; SUBSET=k in the environment keeps every k-th rollout.
It keeps three copies of the weights in memory (about 17 GB at peak): on a machine short of memory or swap, load one
checkpoint at a time instead."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from draftkit import shards, replay, sampler
PROF = replay.profiles("configs/prompts.yaml")
TOPK = max(p["top_k"] for p in PROF.values())

R = "runs/flash-1/trainer"
STOCK = ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17")
out_dir, per = Path(sys.argv[1]), int(sys.argv[2])
SPLIT = "transfer" if "transfer" in out_dir.name else "eval"
out_dir.mkdir(parents=True, exist_ok=True)
rows = shards.load(shards.paths(f"{R}/rollouts", [SPLIT]))
sel = {r["sample_id"] for r in ([r for r in rows if r["profile"] == "greedy"][:150] + [r for r in rows if r["profile"] == "mesh-default"][:150])}
rng = np.random.default_rng(7)
pick = []
for prof in ("greedy", "mesh-default", "thinking", "card-instruct"):
    c = [r for r in rows if r["profile"] == prof and r["sample_id"] not in sel and len(r["gen_ids"]) >= 2
         and (SPLIT == "eval" or len(r["prompt_ids"]) + len(r["gen_ids"]) <= 2600)]
    pick += [c[i] for i in sorted(rng.choice(len(c), min(per, len(c)), replace=False))]
rows = pick
import os
if os.environ.get("SUBSET"):          # every k-th rollout of the same selection: a paired subset of the full run
    rows = rows[::int(os.environ["SUBSET"])]
print(f"{len(rows)} rollouts, {sum(len(r['gen_ids']) for r in rows)} positions", flush=True)

def evaluate(model, rows, max_tokens=6144, chunk=384):
    dev = next(model.parameters()).device
    model.eval()
    W = model.get_output_embeddings().weight.float()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt_ids"]) + len(rows[i]["gen_ids"]))
    res = [None] * len(rows)
    with torch.no_grad():
        while order:
            batch, width = [], 0
            while order:
                i = order[0]; w = len(rows[i]["prompt_ids"]) + len(rows[i]["gen_ids"])
                if batch and max(width, w) * (len(batch) + 1) > max_tokens: break
                batch.append(order.pop(0)); width = max(width, w)
            x = torch.full((len(batch), width), replay.PAD, dtype=torch.long); m = torch.zeros_like(x)
            for b, i in enumerate(batch):
                s = np.concatenate([rows[i]["prompt_ids"], rows[i]["gen_ids"][:-1]]).astype(np.int64)
                x[b, :len(s)], m[b, :len(s)] = torch.from_numpy(s), 1
            h = model.model(input_ids=x.to(dev), attention_mask=m.to(dev)).last_hidden_state
            for b, i in enumerate(batch):
                r = rows[i]; p0, t = len(r["prompt_ids"]), len(r["gen_ids"])
                tid = torch.from_numpy(r["top_ids"].astype(np.int64)).to(dev); tlp = torch.from_numpy(r["top_logp"].astype(np.float32)).to(dev)
                y = torch.from_numpy(r["gen_ids"].astype(np.int64)).to(dev)
                parts = {k: [] for k in ("kl", "tv", "qmax", "hitA", "agree", "rank_t1", "rank_y", "q_t1")}
                tk_i, tk_v = [], []
                for c in range(0, t, chunk):
                    lg = h[b, p0 - 1 + c:p0 - 1 + min(t, c + chunk)].float() @ W.T
                    logq = torch.log_softmax(lg, -1)
                    ti, lp, yy = tid[c:c + chunk], tlp[c:c + chunk], y[c:c + chunk]
                    lq = logq.gather(-1, ti); p, q = lp.exp(), lq.exp()
                    pt, qt = (1 - p.sum(-1)).clamp_min(1e-6), (1 - q.sum(-1)).clamp_min(1e-6)
                    parts["kl"].append((p * (lp - lq)).sum(-1) + pt * (pt.log() - qt.log()))
                    parts["tv"].append(0.5 * ((p - q).abs().sum(-1) + (pt - qt).abs()))
                    v, j = lg.topk(TOPK + 8, dim=-1)       # as replay.draft_topk: a margin, ties to the lower id
                    tk_i.append(j.cpu().numpy()); tk_v.append(v.cpu().numpy())
                    qmax, arg = logq.max(-1)
                    parts["qmax"].append(qmax.exp()); parts["hitA"].append((arg == yy).float()); parts["agree"].append((arg == ti[:, 0]).float())
                    parts["q_t1"].append(lq[:, 0].exp())
                    parts["rank_t1"].append((logq > lq[:, :1]).sum(-1).float() + 1)             # rank of the teacher's top token in the draft
                    parts["rank_y"].append((logq > logq.gather(-1, yy[:, None])).sum(-1).float() + 1)
                res[i] = {k: torch.cat(v).cpu().numpy().astype(np.float32) for k, v in parts.items()}
                # acceptance under the mesh's rules, exactly as replay.acceptances computes it
                qid, qlg = sampler.order(np.concatenate(tk_i), np.concatenate(tk_v))
                qid, qlg = qid[:, :TOPK], qlg[:, :TOPK]
                sp = PROF[r["profile"]]
                pid, plg = sampler.order(r["top_ids"], r["top_logp"])
                acc = {rule: replay.accept(rule, pid, plg, qid, qlg, r["gen_ids"], sp["top_k"], sp["temperature"], sp["top_p"])
                       for rule in replay.rules(sp["temperature"])}
                for rule in "ABC":       # greedy text has rule G only, which B and C equal there
                    res[i]["acc" + rule] = acc.get(rule, acc.get("G")).astype(np.float32)
            del h
            if dev.type == "mps": torch.mps.empty_cache()
    return res

def tau(accs, g=4):
    n = np.array([len(a) for a in accs]); A = np.zeros((len(accs), n.max()))
    for i, a in enumerate(accs): A[i, :len(a)] = a
    P, _ = replay.passes(A, n, g)
    return float(np.maximum(n - 1, 0).sum() / P[:, g - 1].sum())

def summarize(rows, res):
    out = {}
    for prof in ("all", "greedy", "mesh-default", "thinking", "card-instruct"):
        idx = [i for i, r in enumerate(rows) if prof in ("all", r["profile"])]
        cat = lambda k: np.concatenate([res[i][k] for i in idx])
        rt, ry = cat("rank_t1"), cat("rank_y")
        out[prof] = {"positions": int(len(rt)), "kl": float(cat("kl").mean()), "tv": float(cat("tv").mean()),
                     "agree_top1": float(cat("agree").mean()), "hit_written": float(cat("hitA").mean()),
                     **{f"teacher_top1_in_top{k}": float((rt <= k).mean()) for k in (2, 3, 4)},
                     **{f"written_in_top{k}": float((ry <= k).mean()) for k in (2, 3, 4)},
                     "mean_q_on_teacher_top1": float(cat("q_t1").mean()), "mean_qmax": float(cat("qmax").mean())}
        if prof != "all":
            for rule in "ABC":
                out[prof]["tau4_" + rule] = tau([res[i]["acc" + rule] for i in idx])
                out[prof]["acc_" + rule] = float(cat("acc" + rule).mean())
    return out

base = replay.load_draft(*STOCK, dtype=torch.float32)
sd0 = {k: v.detach().clone().float().cpu() for k, v in base.state_dict().items()}
def load_sd(path):
    from safetensors.torch import load_file
    s = {k.replace("model.language_model.", "model."): v.float() for k, v in load_file(str(Path(path) / "model.safetensors")).items()}
    s["lm_head.weight"] = s["model.embed_tokens.weight"]   # tied: a checkpoint writes it once
    assert set(s) == set(sd0), (set(s) ^ set(sd0))
    return s
cache = {}
def sd_of(name):
    if name not in cache: cache[name] = load_sd(f"{R}/train/{name}")
    return cache[name]
_seen = []
def seen_rows():
    """Embedding rows of tokens the training data read or wrote."""
    if not _seen:
        m = np.zeros(248320, bool)
        for r in shards.load(shards.paths(f"{R}/rollouts", ["train"]), columns=["prompt_ids", "gen_ids"]):
            m[r["prompt_ids"]] = True; m[r["gen_ids"]] = True
        _seen.append(torch.from_numpy(m))
    return _seen[0]
EMB = ("model.embed_tokens.weight", "lm_head.weight")
def set_weights(spec):
    spec, *flags = spec.split("|")
    _set(spec)
    new = {k: v.detach().clone().float().cpu() for k, v in base.state_dict().items()} if flags else None
    for fl in flags:
        if fl == "emb=stock":
            for k in EMB: new[k] = sd0[k].clone()
        elif fl == "emb=seen":
            keep = seen_rows()
            e = torch.where(keep[:, None], new[EMB[0]], sd0[EMB[0]])
            for k in EMB: new[k] = e
        elif fl == "body=stock":
            new = {k: (v if k in EMB else sd0[k].clone()) for k, v in new.items()}
        else:
            raise SystemExit(fl)
    if flags: base.load_state_dict(new)
def _set(spec):
    if spec == "stock":
        new = sd0
    elif spec.startswith("mix:"):   # mix:0.5*mix-lr1e-05/ckpt-000120+0.5*kl/ckpt-000120 : stock + sum w_i (ckpt_i - stock)
        new = {k: v.clone() for k, v in sd0.items()}
        for term in spec[4:].split("+"):
            w, name = term.split("*", 1); s = sd_of(name)
            for k in s: new[k] += float(w) * (s[k] - sd0[k])
    else:
        s = sd_of(spec); new = {k: s.get(k, v) for k, v in sd0.items()}
    missing = base.load_state_dict(new, strict=False)
    return missing

for arg in sys.argv[3:]:
    name, spec = arg.split("=", 1)
    f = out_dir / f"{name}.json"
    if f.exists(): print(name, "cached"); continue
    t0 = time.monotonic(); set_weights(spec)
    for k in [k for k in cache if "mix-lr1e-05/ckpt-000120" not in k]: del cache[k]
    res = evaluate(base, rows); s = summarize(rows, res)
    f.write_text(json.dumps({"spec": spec, "summary": s}, indent=1))
    np.savez_compressed(out_dir / f"{name}.npz", profile=np.array([r["profile"] for r in rows]), n=np.array([len(r["gen_ids"]) for r in rows]),
                        p1=np.concatenate([np.exp(r["top_logp"][:, 0]) for r in rows]),
                        **{k: np.concatenate([x[k] for x in res]) for k in res[0]})
    if name in ("stock", "pilot") and SPLIT == "eval":
        import pyarrow.parquet as pq
        acc = {(x["sample_id"], x["rule"]): np.asarray(x["acc"]) for x in pq.read_table(f"{R}/replay/{name}/accept.parquet").to_pylist()}
        same = np.concatenate([acc[(r["sample_id"], "G" if r["profile"] == "greedy" else "A")] == x["hitA"] for r, x in zip(rows, res)])
        dC = np.concatenate([np.abs(acc[(r["sample_id"], "C")] - x["accC"]) for r, x in zip(rows, res) if r["profile"] != "greedy"])
        dB = np.concatenate([np.abs(acc[(r["sample_id"], "B")] - x["accB"]) for r, x in zip(rows, res) if r["profile"] != "greedy"])
        print(f"  check against the trainer's replay ({name}): {same.mean():.5f} of positions give the same accept; mean |diff| rule B {dB.mean():.5f}, rule C {dC.mean():.5f}", flush=True)
    a = s["all"]
    print(f"{name}: {time.monotonic()-t0:.0f}s | KL {a['kl']:.4f} TV {a['tv']:.4f} | agree {a['agree_top1']:.4f} hit {a['hit_written']:.4f} | t1 in top2 {a['teacher_top1_in_top2']:.4f} top4 {a['teacher_top1_in_top4']:.4f}"
          f" | tau4 G {s['greedy']['tau4_A']:.3f} dA {s['mesh-default']['tau4_A']:.3f} dC {s['mesh-default']['tau4_C']:.3f} thA {s['thinking']['tau4_A']:.3f} thC {s['thinking']['tau4_C']:.3f}", flush=True)
