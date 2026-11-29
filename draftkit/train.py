"""The fine-tune: the text model of Qwen3.5-0.8B learns the target's recorded top-40 distributions (losses.kd_loss).

All weights but the embedding table are trained, no adapter. The input is prompt_ids + gen_ids[:-1]; the loss is taken
only at the positions that predict a recorded token, and the output layer is applied to those positions alone,
logit_chunk at a time. Every checkpoint is scored by replay on eval rollouts, next to the loss's own terms on that
text, and best links to the highest. A run keeps them all (float32 safetensors); a configuration of the sweep keeps
its best one. Why the rates, steps and frozen table are what they are: reports/flash-1/training-review.md.
"""
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import losses, replay, shards


def micro_batches(rows, cfg, rng):
    """Whole rollouts in a shuffled order, about positions_per_micro loss positions per micro-batch."""
    batch, n = [], 0
    for i in rng.permutation(len(rows)):
        r = rows[i]
        keep = min(len(r["gen_ids"]), cfg["seq_len"] - len(r["prompt_ids"]) + 1)  # positions that fit seq_len
        if keep < 1:
            continue
        batch.append((r, keep))
        n += keep
        if n >= cfg["positions_per_micro"]:
            yield batch
            batch, n = [], 0
    if batch:
        yield batch


def micro_step(model, batch, w, cfg, scale, prof):
    """Forward and backward of one micro-batch. Returns its loss and loss positions. A loss with eta is taken on the
    distribution the mesh draws from (losses.served_loss), under each rollout's own sampler settings. cfg's select
    keeps that share of the positions, those where a trained reference (each row's ref, from reference_losses) gained
    most on the draft as it is now: the tokens a draft of this size can learn, not those it has or never will."""
    dev = next(model.parameters()).device
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    width = max(len(r["prompt_ids"]) + keep - 1 for r, keep in batch)
    x = torch.full((len(batch), width), replay.PAD, dtype=torch.long)
    m = torch.zeros_like(x)
    rows_, cols, tids, tlps, samp, refs, sel = [], [], [], [], [], [], cfg.get("select")
    for b, (r, keep) in enumerate(batch):
        s = np.concatenate([r["prompt_ids"], r["gen_ids"][:keep - 1]]).astype(np.int64)
        x[b, :len(s)], m[b, :len(s)] = torch.from_numpy(s), 1
        p = len(r["prompt_ids"])
        rows_.append(np.full(keep, b))
        cols.append(np.arange(p - 1, p - 1 + keep))  # the position before each recorded token predicts it
        tids.append(r["top_ids"][:keep])
        tlps.append(r["top_logp"][:keep])
        samp.append(np.tile([prof[r["profile"]][k] for k in ("temperature", "top_p", "top_k")], (keep, 1)))
        refs.append(r["ref"][:keep] if sel else ())
    with torch.autocast(**amp):
        h = model.model(input_ids=x.to(dev), attention_mask=m.to(dev)).last_hidden_state
    h = h[torch.from_numpy(np.concatenate(rows_)).to(dev), torch.from_numpy(np.concatenate(cols)).to(dev)]
    ids = torch.from_numpy(np.concatenate(tids).astype(np.int64)).to(dev)
    lps = torch.from_numpy(np.concatenate(tlps)).to(dev)
    sp = torch.from_numpy(np.concatenate(samp).astype(np.float32)).to(dev)  # temperature, top_p, top_k per position
    rf = torch.from_numpy(np.concatenate(refs).astype(np.float32)).to(dev)
    hd, n, total = h.detach().requires_grad_(), len(ids), 0.0
    for c in range(0, n, cfg["logit_chunk"]):  # only one chunk's logits exist at a time
        sl = slice(c, c + cfg["logit_chunk"])
        with torch.autocast(**amp):
            logits = model.lm_head(hd[sl])
        if "eta" in w:
            loss = losses.served_loss(logits, ids[sl], lps[sl], *sp[sl].T, w["eta"])
        elif sel:
            loss = losses.kd_loss(logits, ids[sl], lps[sl], **w, mean=False)
            gap = loss.detach() - rf[sl]
            loss = loss[gap >= gap.topk(max(1, round(sel * len(gap)))).values[-1]].mean()
        else:
            loss = losses.kd_loss(logits, ids[sl], lps[sl], **w)
        part = loss * logits.shape[0] / n
        (part * scale).backward()
        total += part.item()
    h.backward(hd.grad)
    return total, n


def lr_factor(s, total, warmup):
    """The rate at step s of a run of total steps, as a share of lr: a linear warm-up of warmup steps times a cosine
    to zero. A number of steps and not a share of the run: Adam's first steps move every weight by the full rate
    whatever its gradient, and the pilot's short runs, whose share came to 3 and 6 steps, scored below the stock
    draft before they recovered. An eighth of the run at most, so that a run of a few steps still reaches lr."""
    return min(1, (s + 1) / max(1, min(warmup, total // 8))) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))


def save(model, d):
    """A checkpoint as float32 safetensors with its config: what export and replay load. Not bf16: the stock weights
    sit on the bf16 grid and a fine-tune moves most of them by about one step of it, so the pilot's chosen checkpoint
    was saved with 27% of its weights back at their stock value."""
    model.save_pretrained(d, safe_serialization=True)


def reference_losses(model, rows, w):
    """The loss of a trained draft at every recorded position of every rollout, for token selection (micro_step)."""
    out = [np.zeros(len(r["gen_ids"]), np.float32) for r in rows]

    def each(i, c, lg, ti, tl):
        out[i][c:c + len(lg)] = losses.kd_loss(lg, ti, tl, **w, mean=False).cpu().numpy()
    replay.draft_topk(model, rows, 1, each=each)
    return out


def evaluate(model, evals, prof, stock=None):
    """A checkpoint's row on the selection rollouts: the primary score, the loss's own terms and the share of
    positions where the draft's top token is the target's on that held-out text, and, against the stock draft's
    accepts, the share of positions fixed and broken. score_c is the score with mesh-default read under rule C.
    Returns the row and the accepts under the rules the primary score reads (G on greedy text, A on the rest)."""
    st = dict.fromkeys(("kl", "tv", "agree", "positions"), 0)

    def each(i, c, lg, ti, tl):
        st["kl"] += losses.kd_loss(lg, ti, tl, 1, 0, mean=False).sum().item()
        st["tv"] += losses.kd_loss(lg, ti, tl, 0, 1, mean=False).sum().item()
        st["agree"] += (lg.argmax(-1) == ti[:, 0]).sum().item()
        st["positions"] += len(ti)
    acc = replay.acceptances(model, evals, prof, each)
    groups = {k: v[:2] for k, v in replay.grouped(evals, replay.dp(acc, 4), ["profile"]).items()}
    s, parts = replay.score_parts(groups)
    hit = np.concatenate([a[rule] for a in acc for rule in "GA" if rule in a]) > 0
    row = {"score": s, "parts": parts, "score_c": replay.score_parts(groups, rule="C")[0],
           **{k: st[k] / st["positions"] for k in ("kl", "tv", "agree")}}
    if stock is not None:
        row |= {"fixed": float((hit & ~stock).mean()), "broken": float((stock & ~hit).mean())}
    return row, hit


def train_one(cfg, rows, evals, prof, out, w, lr, best_only=False):
    """One configuration, to its end. A finished one (result.json) is not trained again. best_only: the best checkpoint
    so far waits outside out and moves in at the end, so the pulls bring home one checkpoint and not every one.
    cfg may also carry seed (the order of the data), steps (in place of epochs: the learning curve gives every size of
    data the same number), freeze_embeddings (false trains the embedding table too) and select (token selection, see
    micro_step). A loss made for rule C (one with eta) keeps and names as best the checkpoint that scores highest
    under C."""
    out = Path(out)
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.get("seed", 0))
    rng = np.random.default_rng(cfg.get("seed", 0))
    model = replay.load_draft(cfg["model"], cfg.get("revision"))
    model.config.use_cache = False
    if cfg.get("freeze_embeddings", True):  # tied to the output layer: a third of the weights. Adam moved them as far
        model.get_input_embeddings().weight.requires_grad_(False)  # as the rest and the pilot gained nothing from it
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                            weight_decay=cfg["weight_decay"], fused=dev.type == "cuda")
    per_epoch = math.ceil(sum(1 for _ in micro_batches(rows, cfg, np.random.default_rng(0))) / cfg["micro_per_step"])
    total = cfg.get("steps") or per_epoch * cfg["epochs"]
    (out / "config.json").write_text(json.dumps({**cfg, "loss": w, "lr": lr, "rollouts": len(rows), "steps": total},
                                                indent=1))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, cfg["warmup_steps"]))
    every = max(1, total // (cfg["epochs"] * cfg["checkpoints_per_epoch"]))
    log = open(out / "metrics.jsonl", "a")
    stock, base = evaluate(model, evals, prof)  # step 0 is the stock draft: every checkpoint is read against it
    key = "score_c" if "eta" in w else "score"
    log.write(json.dumps({"checkpoint": {"step": 0, "epoch": 0, "ckpt": None, **stock}}) + "\n")
    step, epoch, scores, t0 = 0, 0, [], time.monotonic()
    held = tempfile.mkdtemp() if best_only else None
    while step < total:
        micro = list(micro_batches(rows, cfg, rng))
        for i in range(0, len(micro), cfg["micro_per_step"]):
            group = micro[i:i + cfg["micro_per_step"]]
            loss = n = 0
            for b in group:
                lb, nb = micro_step(model, b, w, cfg, 1 / len(group), prof)
                loss, n = loss + lb / len(group), n + nb
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log.write(json.dumps({"step": step, "epoch": epoch, "loss": loss, "positions": n,
                                  "grad_norm": round(norm.item(), 4), "lr": sched.get_last_lr()[0],
                                  "s": round(time.monotonic() - t0, 1)}) + "\n")
            log.flush()
            if step % every == 0 or step == total:
                ck = out / f"ckpt-{step:06d}"
                if not best_only:
                    save(model, ck)
                row, _ = evaluate(model, evals, prof, base)
                if best_only and all(row[key] > x[key] for x in scores):
                    save(model, held)
                scores.append({"step": step, "epoch": epoch, "ckpt": ck.name, **row})
                log.write(json.dumps({"checkpoint": scores[-1]}) + "\n")
                log.flush()
                print(f"{out.name} step {step}/{total}: loss {loss:.4f}, tau(4) {row['score']:.3f} "
                      f"({row['score'] / stock['score'] - 1:+.2%} on stock), under C {row['score_c']:.3f} "
                      f"({row['score_c'] / stock['score_c'] - 1:+.2%}), KL {row['kl']:.4f}, TV {row['tv']:.4f}, "
                      f"top token {row['agree']:.2%}, fixed {row['fixed']:.2%}, broken {row['broken']:.2%}", flush=True)
            if step == total:
                break
        epoch += 1
    best = max(scores, key=lambda x: x[key])
    if best_only:
        shutil.rmtree(out / best["ckpt"], ignore_errors=True)  # of an earlier try that did not finish
        shutil.move(held, out / best["ckpt"])
    link = out / "best"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(best["ckpt"])
    res = {"name": out.name, "loss": w, "lr": lr, "rollouts": len(rows),
           "tokens": int(sum(len(r["gen_ids"]) for r in rows)), "steps": total, "stock": stock, "best": best,
           "checkpoints": scores}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    return res


def curve_size(curve, pilot_tokens, cap, gain=0.015):
    """G3 (c): the data size where one more doubling adds under 1.5%, from the learning curve's last two doublings,
    assuming the gains keep shrinking by the same ratio. A suggestion: the plan sets thresholds, a person decides."""
    g = [b["score"] / a["score"] - 1 for a, b in zip(curve, curve[1:])]
    if not g or g[-1] < gain:
        return pilot_tokens, g
    r = g[-1] / g[-2] if len(g) > 1 and 0 < g[-1] < g[-2] else 0.5
    tokens, nxt = pilot_tokens, g[-1] * r
    while nxt >= gain and tokens * 2 <= cap:
        tokens, nxt = tokens * 2, nxt * r
    return tokens, g


def sweep(cfg, rows, evals, prof, out):
    """The sweep's losses at lr; the best of them at the sweep's rates; the best of all once more with the embedding
    table trained, the best two from other orders of the data, the best rate with each loss made for a mesh that
    reads the draft's distribution, and the best again on the share of positions where its own checkpoint gained most
    on the draft in training (extra: they are read, not chosen from); then the best on fractions of the data, each
    for the full run's steps, so that the curve measures data and not steps."""
    def one(rows, name, w, lr, **over):  # a configuration of the sweep keeps its best checkpoint only
        return train_one({**cfg, **over}, rows, evals, prof, out / name, w, lr, best_only=True)

    def brief(r):  # a run as its best checkpoint's row
        return {"loss": r["loss"], "lr": r["lr"], **{k: v for k, v in r["best"].items() if k not in ("epoch", "parts")}}

    sw = cfg["sweep"]
    runs = {n: one(rows, n, cfg["losses"][n], cfg["lr"]) for n in sw.get("losses", cfg["losses"])}
    top = max(runs, key=lambda n: runs[n]["best"]["score"])
    for lr in sw["lrs"]:
        runs[f"{top}-lr{lr:g}"] = one(rows, f"{top}-lr{lr:g}", cfg["losses"][top], lr)
    ranked = sorted(runs, key=lambda n: runs[n]["best"]["score"])
    best = ranked[-1]
    b = runs[best]
    extra = {}
    if sw.get("embeddings"):
        extra[f"{best}-emb"] = one(rows, f"{best}-emb", b["loss"], b["lr"], freeze_embeddings=False)
    for seed in sw.get("seeds", []):
        for n in ranked[-2:]:
            extra[f"{n}-seed{seed}"] = one(rows, f"{n}-seed{seed}", runs[n]["loss"], runs[n]["lr"], seed=seed)
    for n in sw.get("served", []):
        extra[n] = one(rows, n, cfg["losses"][n], b["lr"])
    if sw.get("select"):
        name = f"{best}-top{sw['select']:g}"
        if not (out / name / "result.json").exists():  # the reference: the best run's checkpoint, on every train row
            ref = replay.load_draft(str(out / best / b["best"]["ckpt"]))
            for r, x in zip(rows, reference_losses(ref, rows, b["loss"])):
                r["ref"] = x
            del ref
        extra[name] = one(rows, name, b["loss"], b["lr"], select=sw["select"])
    curve = []
    for f in sw["curve"]:
        r = one(rows[:int(f * len(rows))], f"{best}-data{f:g}", b["loss"], b["lr"], steps=b["steps"])
        curve.append({"fraction": f, "tokens": r["tokens"], **brief(r)})
    curve.append({"fraction": 1.0, "tokens": b["tokens"], **brief(b)})
    loss_name = next(n for n, w in cfg["losses"].items() if w == b["loss"])
    size, gains = curve_size(curve, b["tokens"], cap=20e6)
    res = {"best": {"run": best, "loss": loss_name, "lr": b["lr"], "score": b["best"]["score"],
                    "checkpoint": f"{best}/{b['best']['ckpt']}"},
           "stock": b["stock"], "runs": {n: brief(r) for n, r in runs.items()},
           "extra": {n: brief(r) for n, r in extra.items()},
           "curve": curve, "gains_per_doubling": gains, "suggested_tokens": size}
    (out / "sweep.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def main(config, out, rollouts, sweep_name=None, config_name=None, profiles_file="configs/prompts.yaml",
         sweep_file=None):
    cfg = yaml.safe_load(Path(config).read_text())
    out = Path(out)
    rows = shards.load(shards.paths(rollouts, ["train"]))
    if not rows:
        raise SystemExit(f"no train shards under {rollouts}")
    evals = [r for r in shards.load(shards.paths(rollouts, ["eval"]))]
    per = cfg["replay_rollouts"] // 2
    evals = ([r for r in evals if r["profile"] == "greedy"][:per] +
             [r for r in evals if r["profile"] == "mesh-default"][:per])
    prof = replay.profiles(profiles_file)
    if sweep_name:
        return sweep(cfg, rows, evals, prof, out)
    if config_name == "best":
        s = json.loads(Path(sweep_file or out.parent / "sweep.json").read_text())["best"]
        w, lr = cfg["losses"][s["loss"]], s["lr"]
    else:
        w, lr = cfg["losses"][config_name or cfg["loss"]], cfg["lr"]
    return train_one(cfg, rows, evals, prof, out, w, lr)
