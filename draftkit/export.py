"""A checkpoint to GGUF bf16 (the pinned llama.cpp's converter), then Q8_0 and Q4_K_M, with G4's checks.

The checkpoint is saved with the target's tokenizer files, so that no tool tokenizes text for the draft with the
0.8B's pre-tokenizer. The quantisation check is llama-perplexity --kl-divergence of each against bf16 on eval text;
its "same top p" is the top-token agreement G4 asks for.

With calib (train rollouts) the Q4_K_M file is made the way the file the mesh loads today was: with an importance
matrix, here of text the target wrote, and with that file's mix of precisions, which infra/q4-mesh.types spells out
for the pinned converter's tensor names: the recurrent layers' decay and write weights in float32, their projections
at 6 bits, half of their outputs at 8, the attention layers' keys and outputs at 5. On run flash-3's test set a
Q4_K_M with a matrix alone yields 0.24% fewer tokens per pass than today's file of the same weights, and this one
0.24% more (reports/flash-3/plan.md, section 6).
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import shards, vocab
from .render import Renderer

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
MIX = Path("infra/q4-mesh.types")
MIX_TENSORS = 59  # the tensors it changes at the pinned model and tag: 18 + 18 + 9 recurrent, 14 attention


def sh(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run([str(c) for c in cmd], **kw)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd[0]}\n" + "\n".join(str(r.stderr or "").splitlines()[-15:]))
    return r


def tool(llama_cpp, name):
    p = Path(llama_cpp or ".") / "build" / "bin" / name
    if p.exists():
        return str(p)
    found = shutil.which(name)
    if not found:
        raise SystemExit(f"{name} not found in {p.parent} or on PATH")
    print(f"warning: {name} from PATH ({found}), not from {llama_cpp}: a converter newer than the binaries may write "
          "tensor layouts they cannot load", flush=True)
    return found


def eval_text(rollouts, model_dir, n_tokens, path):
    """Text the target wrote on held-out prompts (eval, then transfer), about n_tokens of it."""
    ren, parts, n = Renderer(model_dir), [], 0
    for r in shards.load(shards.paths(rollouts, ["eval", "transfer"]), columns=["gen_ids"]):
        parts.append(ren.decode(r["gen_ids"]))
        n += len(r["gen_ids"])
        if n >= n_tokens:
            break
    path.write_text("\n\n".join(parts))


def calib_text(rollouts, model_dir, n_tokens, path):
    """Train rollouts as the draft reads them, prompt and reply with their special tokens: a random draw of about
    n_tokens."""
    ren, parts, n = Renderer(model_dir), [], 0
    rows = shards.load(shards.paths(rollouts, ["train"]), columns=["prompt_ids", "gen_ids"])
    for i in np.random.default_rng(0).permutation(len(rows)):
        parts.append(ren.decode([*rows[i]["prompt_ids"], *rows[i]["gen_ids"]]))
        n += len(rows[i]["prompt_ids"]) + len(rows[i]["gen_ids"])
        if n >= n_tokens:
            break
    path.write_text("\n".join(parts))


def export(checkpoint, out, llama_cpp, target_dir, target_gguf=None, rollouts=None, kl_tokens=10000, calib=None,
           calib_tokens=400_000):
    out = Path(out)
    hf = out / "hf"
    shutil.copytree(Path(checkpoint).resolve(), hf, dirs_exist_ok=True)
    for f in TOKENIZER_FILES:
        shutil.copy(Path(target_dir) / f, hf / f)
    bf16 = out / "draft-bf16.gguf"
    if not bf16.exists():  # the text model has no MTP block, and a draft needs none
        sh([sys.executable, Path(llama_cpp) / "convert_hf_to_gguf.py", hf, "--outtype", "bf16", "--outfile", bf16,
            "--no-mtp"])
    mix = []
    if calib:
        matrix = out / "imatrix.gguf"
        if not matrix.exists():
            calib_text(calib, target_dir, calib_tokens, out / "calib.txt")
            sh([tool(llama_cpp, "llama-imatrix"), "-m", bf16, "-f", out / "calib.txt", "-o", matrix, "--parse-special",
                "-c", "512", "-ngl", "99"], capture_output=True)
        mix = ["--imatrix", matrix, "--tensor-type-file", MIX]
    for q in ("Q8_0", "Q4_K_M"):
        if not (out / f"draft-{q}.gguf").exists():
            r = sh([tool(llama_cpp, "llama-quantize"), *(mix if q == "Q4_K_M" else []), bf16, out / f"draft-{q}.gguf",
                    q], capture_output=True, text=True)
            n = (r.stdout + r.stderr).count("applying manual override")
            if q == "Q4_K_M" and mix and n != MIX_TENSORS:  # a converter that names its tensors otherwise
                (out / f"draft-{q}.gguf").unlink()
                raise SystemExit(f"{MIX} changed the precision of {n} tensors, not {MIX_TENSORS}: no Q4_K_M was kept")

    check = {"vocab": vocab.compare(target_gguf, bf16) if target_gguf else None}
    if rollouts:
        text, base = out / "eval.txt", out / "kl-base.bin"  # the base logits are ~0.5 MB a token: deleted after
        eval_text(rollouts, target_dir, kl_tokens, text)
        ppl = tool(llama_cpp, "llama-perplexity")
        sh([ppl, "-m", bf16, "-f", text, "-c", "512", "--kl-divergence-base", base], capture_output=True)
        for q in ("Q8_0", "Q4_K_M"):
            r = sh([ppl, "-m", out / f"draft-{q}.gguf", "-f", text, "-c", "512", "--kl-divergence-base", base,
                    "--kl-divergence"], capture_output=True, text=True)
            (out / f"kl-{q}.log").write_text(r.stdout + r.stderr)
            same = re.search(r"Same top p\s*:\s*([\d.]+)", r.stdout + r.stderr)
            kld = re.search(r"Mean\s+KLD\s*:\s*([\d.eE+-]+)", r.stdout + r.stderr)
            check[q] = {"same_top_p": float(same.group(1)) if same else None,
                        "mean_kld": float(kld.group(1)) if kld else None}
        base.unlink(missing_ok=True)
        q4 = check["Q4_K_M"]["same_top_p"]
        check["g4_quant"] = q4 is not None and q4 >= 99.0  # agrees with bf16 on the top token within 1 point
    # A model dir for the mesh: the GGUF next to the checkpoint's config and the target's tokenizer and template
    mesh = out / "mesh-model"
    mesh.mkdir(exist_ok=True)
    for f in ["config.json"] + TOKENIZER_FILES:
        shutil.copy(hf / f, mesh / f)
    shutil.copy(out / "draft-Q4_K_M.gguf", mesh / "draft-Q4_K_M.gguf")
    check["next"] = ("G4 also needs: llama-server with the target and --spec-type draft-simple -md draft-Q4_K_M.gguf "
                     "(level 2 starts it), and in splitmeshai `bin/consumer -model <mesh-model>` loading it")
    (out / "check.json").write_text(json.dumps(check, indent=1))
    shutil.rmtree(hf)  # the converter's input: a copy of the checkpoint, which train/ keeps
    print(json.dumps(check, indent=1))
    return check
