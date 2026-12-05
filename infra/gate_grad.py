"""Does the float mode of the linear-attention kernels change the gradients of the gate parameters?

    .venv/bin/python infra/gate_grad.py configs/train.flash3.yaml --rollouts /workspace/run/rollouts \
        --out /workspace/run/gate_grad.json

Version 0.6.0 of flash-linear-attention can get the float32 gradient of the Gated DeltaNet's gates wrong under
Triton's default float mode, and TRITON_F32_DEFAULT=ieee cures it (FLA issue 1802; reports/flash-3/plan.md, section 2).
This takes one micro-batch, the first that training's batching makes of the first train shard, through
draftkit.train.micro_step with the config's mix loss on the stock draft, twice: with the variable unset ("default")
and with it set to ieee. The mode is read when a kernel compiles, so each run is a process of its own with a Triton
cache of its own: both compile afresh, and the cache that training uses is left as it was.

It writes one JSON: the loss of each run and, per group of parameters (a name without its layer), the default run's
gradients against the ieee run's: the relative L2 difference and the cosine over the group's tensors together, and
the largest relative L2 difference of one of them. The groups are the gate parameters, A_log and dt_bias and the
projections of the decay and the write gate (in_proj_a, in_proj_b), and a few ordinary weights beside them.

CUDA only: elsewhere transformers runs its PyTorch reference of the Gated DeltaNet and there is no kernel to ask.
"""
import argparse
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

GATES = ("linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight")
OTHERS = ("linear_attn.in_proj_qkv.weight", "linear_attn.out_proj.weight", "mlp.down_proj.weight")


def group(name):
    """A parameter's group if this check reads it: its name without the layer, model.layers.3.linear_attn.A_log."""
    g = re.sub(r"^model\.layers\.\d+\.", "", name)
    return g if g in GATES + OTHERS else None


def compare(a, b):
    """Two runs' gradients, {parameter name: tensor} each, per group: a's against b's."""
    import torch
    out = {}
    for g in GATES + OTHERS:
        names = [n for n in a if group(n) == g]
        x, y = (torch.cat([t[n].double().flatten() for n in names]) for t in (a, b))
        out[g] = {"gate": g in GATES, "tensors": len(names), "rel_l2": ((x - y).norm() / y.norm()).item(),
                  "cosine": (x @ y / (x.norm() * y.norm())).item(),
                  "worst_rel_l2": max(((a[n].double() - b[n].double()).norm() / b[n].double().norm()).item()
                                      for n in names)}
    return out


def one(a):
    """A run: the micro-batch's loss and the gradients of the groups, into a.one. The embedding table is frozen and
    the layers are checkpointed, as the arms train: a micro-batch needs that to fit the card."""
    import numpy as np
    import torch
    import yaml

    from draftkit import replay, shards, train
    cfg = yaml.safe_load(Path(a.config).read_text())
    torch.manual_seed(0)
    model = replay.load_draft(cfg["model"], cfg.get("revision"))
    model.config.use_cache = False
    model.get_input_embeddings().weight.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    rows = shards.load(shards.paths(a.rollouts, ["train"])[:1])
    batch = next(train.micro_batches(rows, cfg, np.random.default_rng(0)))
    loss, positions = train.micro_step(model, batch, cfg["losses"]["mix"], cfg, 1.0, replay.profiles(a.profiles))
    torch.save({"loss": loss, "positions": positions, "rollouts": len(batch),
                "grads": {n: p.grad.float().cpu() for n, p in model.named_parameters() if group(n)}}, a.one)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="the train config: its model, its batching and its mix loss")
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--profiles", default="configs/prompts.flash3.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--one", help=argparse.SUPPRESS)  # set for a run's own process: where it saves its gradients
    a = ap.parse_args(argv)
    import torch
    if not torch.cuda.is_available():
        sys.exit("infra/gate_grad.py needs CUDA: without it transformers runs its PyTorch reference of the Gated "
                 "DeltaNet, and there is no kernel whose float mode could change a gradient")
    if a.one:
        return one(a)
    res = {"versions": {p: importlib.metadata.version(p) for p in ("torch", "triton", "flash-linear-attention")}}
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("default", "ieee"):
            env = {k: v for k, v in os.environ.items() if k != "TRITON_F32_DEFAULT"}
            env["TRITON_CACHE_DIR"] = f"{tmp}/triton-{mode}"
            if mode == "ieee":
                env["TRITON_F32_DEFAULT"] = "ieee"
            subprocess.run([sys.executable, __file__, a.config, "--rollouts", a.rollouts, "--profiles", a.profiles,
                            "--out", a.out, "--one", f"{tmp}/{mode}.pt"], env=env, check=True)
            runs[mode] = torch.load(f"{tmp}/{mode}.pt")
    res |= {"rollouts": runs["ieee"]["rollouts"], "positions": runs["ieee"]["positions"],
            "loss": {mode: r["loss"] for mode, r in runs.items()},
            "default_against_ieee": compare(runs["default"]["grads"], runs["ieee"]["grads"])}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
