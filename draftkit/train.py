"""The fine-tune: the text model of Qwen3.5-0.8B learns the target's recorded top-40 distributions (losses.kd_loss).

All weights are trained, no adapter. The input is prompt_ids + gen_ids[:-1]; the loss is taken only at the positions
that predict a recorded token, and the output layer is applied to those positions alone, logit_chunk at a time.
Every checkpoint is scored by replay on eval rollouts, and best links to the highest. A run keeps them all (bf16
safetensors); a configuration of the sweep keeps its best one.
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


def micro_step(model, batch, w, cfg, scale):
    """Forward and backward of one micro-batch. Returns its loss and loss positions."""
    dev = next(model.parameters()).device
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    width = max(len(r["prompt_ids"]) + keep - 1 for r, keep in batch)
    x = torch.full((len(batch), width), replay.PAD, dtype=torch.long)
    m = torch.zeros_like(x)
    rows_, cols, tids, tlps = [], [], [], []
    for b, (r, keep) in enumerate(batch):
        s = np.concatenate([r["prompt_ids"], r["gen_ids"][:keep - 1]]).astype(np.int64)
        x[b, :len(s)], m[b, :len(s)] = torch.from_numpy(s), 1
        p = len(r["prompt_ids"])
        rows_.append(np.full(keep, b))
        cols.append(np.arange(p - 1, p - 1 + keep))  # the position before each recorded token predicts it
        tids.append(r["top_ids"][:keep])
        tlps.append(r["top_logp"][:keep])
    with torch.autocast(**amp):
        h = model.model(input_ids=x.to(dev), attention_mask=m.to(dev)).last_hidden_state
    h = h[torch.from_numpy(np.concatenate(rows_)).to(dev), torch.from_numpy(np.concatenate(cols)).to(dev)]
    ids = torch.from_numpy(np.concatenate(tids).astype(np.int64)).to(dev)
    lps = torch.from_numpy(np.concatenate(tlps)).to(dev)
    hd, n, total = h.detach().requires_grad_(), len(ids), 0.0
    for c in range(0, n, cfg["logit_chunk"]):  # only one chunk's logits exist at a time
        with torch.autocast(**amp):
            logits = model.lm_head(hd[c:c + cfg["logit_chunk"]])
        loss = losses.kd_loss(logits, ids[c:c + cfg["logit_chunk"]], lps[c:c + cfg["logit_chunk"]], **w)
        part = loss * logits.shape[0] / n
        (part * scale).backward()
        total += part.item()
    h.backward(hd.grad)
    return total, n


def lr_factor(s, total, warmup_share):
    """The rate at step s of a run of total steps, as a share of lr: a linear warm-up times a cosine to zero. The
    warm-up is a share of the run, not a number of steps: the pilot's sweep and learning curve run 20 to 170 steps
    and the full run about 1,700, and 200 steps of warm-up would leave the short ones at a fifth of lr or less."""
    return min(1, (s + 1) / max(1, round(warmup_share * total))) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))


def save(model, d):
    """A checkpoint as bf16 safetensors with its config: what export and replay load. Vectors (norms, the DeltaNet
    decay and dt bias) stay float32 as the base checkpoint keeps them. Tied weights (the output layer is the
    embedding) are written once; loading ties them again."""
    sd, seen = {}, set()
    for k, v in model.state_dict().items():
        if v.data_ptr() not in seen:
            seen.add(v.data_ptr())
            sd[k] = v.detach().to(torch.bfloat16 if v.ndim >= 2 else torch.float32)
    model.save_pretrained(d, state_dict=sd, safe_serialization=True)


def train_one(cfg, rows, evals, prof, out, w, lr, best_only=False):
    """One configuration, to its end. A finished one (result.json) is not trained again. best_only: the best checkpoint
    so far waits outside out and moves in at the end, so the pulls bring home one checkpoint and not every one."""
    out = Path(out)
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"loss": w, "lr": lr, "rollouts": len(rows), **cfg}, indent=1))
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = replay.load_draft(cfg["model"], cfg.get("revision"), dtype=torch.float32)
    model.config.use_cache = False
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"], fused=dev.type == "cuda")
    per_epoch = math.ceil(sum(1 for _ in micro_batches(rows, cfg, np.random.default_rng(0))) / cfg["micro_per_step"])
    total = per_epoch * cfg["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, cfg["warmup_share"]))
    every = max(1, per_epoch // cfg["checkpoints_per_epoch"])
    log = open(out / "metrics.jsonl", "a")
    step, scores, t0 = 0, [], time.monotonic()
    held = tempfile.mkdtemp() if best_only else None
    for epoch in range(cfg["epochs"]):
        micro = list(micro_batches(rows, cfg, rng))
        for i in range(0, len(micro), cfg["micro_per_step"]):
            group = micro[i:i + cfg["micro_per_step"]]
            loss = n = 0
            for b in group:
                lb, nb = micro_step(model, b, w, cfg, 1 / len(group))
                loss, n = loss + lb / len(group), n + nb
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log.write(json.dumps({"step": step, "epoch": epoch, "loss": loss, "positions": n,
                                  "lr": sched.get_last_lr()[0], "s": round(time.monotonic() - t0, 1)}) + "\n")
            log.flush()
            if step % every == 0 or step == total:
                ck = out / f"ckpt-{step:06d}"
                if not best_only:
                    save(model, ck)
                s, parts = replay.score(model, evals, prof)
                if best_only and all(s > x["score"] for x in scores):
                    save(model, held)
                scores.append({"step": step, "epoch": epoch, "ckpt": ck.name, "score": s, "parts": parts})
                log.write(json.dumps({"checkpoint": scores[-1]}) + "\n")
                log.flush()
                print(f"{out.name} step {step}/{total}: loss {loss:.4f}, tau(4) {s:.3f} {parts}", flush=True)
    best = max(scores, key=lambda x: x["score"])
    if best_only:
        shutil.rmtree(out / best["ckpt"], ignore_errors=True)  # of an earlier try that did not finish
        shutil.move(held, out / best["ckpt"])
    link = out / "best"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(best["ckpt"])
    res = {"name": out.name, "loss": w, "lr": lr, "rollouts": len(rows),
           "tokens": int(sum(len(r["gen_ids"]) for r in rows)), "best": best, "checkpoints": scores}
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
    """Every loss at lr; the best of them at the sweep's rates; the best of all on fractions of the pilot data."""
    def one(rows, name, w, lr):  # a configuration of the sweep keeps its best checkpoint only
        return train_one(cfg, rows, evals, prof, out / name, w, lr, best_only=True)

    runs = {n: one(rows, n, cfg["losses"][n], cfg["lr"]) for n in cfg["losses"]}
    top = max(runs, key=lambda n: runs[n]["best"]["score"])
    for lr in cfg["sweep"]["lrs"]:
        runs[f"{top}-lr{lr:g}"] = one(rows, f"{top}-lr{lr:g}", cfg["losses"][top], lr)
    best = max(runs, key=lambda n: runs[n]["best"]["score"])
    b = runs[best]
    curve = []
    for f in cfg["sweep"]["curve"]:
        r = one(rows[:int(f * len(rows))], f"{best}-data{f:g}", b["loss"], b["lr"])
        curve.append({"fraction": f, "tokens": r["tokens"], "score": r["best"]["score"]})
    curve.append({"fraction": 1.0, "tokens": b["tokens"], "score": b["best"]["score"]})
    loss_name = next(n for n, w in cfg["losses"].items() if w == b["loss"])
    size, gains = curve_size(curve, b["tokens"], cap=20e6)
    res = {"best": {"run": best, "loss": loss_name, "lr": b["lr"], "score": b["best"]["score"],
                    "checkpoint": f"{best}/{b['best']['ckpt']}"},
           "runs": {n: {"loss": r["loss"], "lr": r["lr"], "score": r["best"]["score"]} for n, r in runs.items()},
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
