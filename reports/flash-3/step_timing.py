"""Speed and memory of a training step on a trainer, before its arms start: a batch as one padded tensor against
the same batch as three forwards of similar length (forward_parts, plan section 5.4).

    infra/vast.sh ssh flash-3 trainer 'cd /workspace/draft && TRITON_F32_DEFAULT=ieee .venv/bin/python - \
        configs/train.flash3.yaml /workspace/run/rollouts' < reports/flash-3/step_timing.py

It sets the model up as an arm does (the embedding table frozen, the layers checkpointed, Adam and the running
average on the card) and moves no weight: the rate is 0. For each setting it runs the micro-batch with the most
padded input once, for the peak of memory, then the first STEPS micro-batches of training's own batching of the
first 12 train shards, for loss positions a second. One JSON line per setting.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from draftkit import replay, shards, train

STEPS = 20


def main(config, rollouts, profiles="configs/prompts.flash3.yaml"):
    cfg = yaml.safe_load(Path(config).read_text())
    prof = replay.profiles(profiles)
    rows = shards.load(shards.paths(rollouts, ["train"])[:12])
    model = replay.load_draft(cfg["model"], cfg.get("revision"))
    model.config.use_cache = False
    model.get_input_embeddings().weight.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    dev = next(model.parameters()).device
    cuda = dev.type == "cuda"
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0, weight_decay=cfg["weight_decay"], fused=cuda)
    avg = [p.detach().clone() for p in params]  # the running average an arm keeps: 2.2 GiB
    micro = list(train.micro_batches(rows, cfg, np.random.default_rng(0)))
    padded = lambda b, k: sum(max(len(b[i][0]["prompt_ids"]) + b[i][1] - 1 for i in part) * len(part)
                              for part in np.array_split(np.arange(len(b)), min(k, len(b))))
    by_len = lambda b: sorted(b, key=lambda x: len(x[0]["prompt_ids"]) + x[1])
    w = cfg["losses"][cfg["loss"]]

    def step(batch, c):
        _, n = train.step_parts(model, batch, w, c, 1.0, prof)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        return n

    for parts in (cfg.get("forward_parts", 1), 1):
        c = {**cfg, "forward_parts": parts}
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        step(max(micro, key=lambda b: padded(by_len(b), parts)), c)  # also the kernels' first call
        if cuda:
            torch.cuda.synchronize()
        t, n = time.monotonic(), sum(step(b, c) for b in micro[:STEPS])
        if cuda:
            torch.cuda.synchronize()
        s = time.monotonic() - t
        tokens = sum(padded(by_len(b), parts) for b in micro[:STEPS])
        print(json.dumps({"forward_parts": parts, "device": torch.cuda.get_device_name() if cuda else dev.type,
                          "steps": min(STEPS, len(micro)), "positions_per_s": round(n / s),
                          "input_tokens_per_s": round(tokens / s), "input_tokens_per_position": round(tokens / n, 2),
                          "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1) if cuda else None}), flush=True)
    del avg


if __name__ == "__main__":
    main(*sys.argv[1:])
