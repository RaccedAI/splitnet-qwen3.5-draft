"""The prompt manifest: one JSON line per rollout (split, source, row, messages, profile and its sampler, seed).

Built once from pinned dataset revisions with a fixed seed; its sha256 names the run. Splits: train; eval, prompts of
the train sources that training never sees; transfer, prompts of one source left out of training altogether.
"""
import glob
import hashlib
import json
import string
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from .render import Renderer


def _rows(src):
    if src.get("files"):  # your own prompts: JSON lines, each with "messages"
        return [json.loads(line) for f in sorted(glob.glob(src["files"])) for line in open(f) if line.strip()]
    import datasets
    return datasets.load_dataset(src["repo"], src.get("config"), split=src["split"], revision=src["revision"])


def _messages(src, row, rng):
    """The conversation up to its first user turn, or the first of the source's templates whose fields are set."""
    if src.get("messages"):
        msgs = []
        for m in row[src["messages"]]:
            msgs.append({"role": m["role"], "content": m["content"]})
            if m["role"] == "user":
                return msgs
        return None
    row = dict(row)
    if src.get("instructions"):
        row["instruction"] = src["instructions"][rng.integers(len(src["instructions"]))]
    for t in [src["user"]] if isinstance(src["user"], str) else src["user"]:
        if all(row.get(f) for _, f, _, _ in string.Formatter().parse(t) if f):
            return [{"role": "user", "content": t.format_map(row)}]
    return None


def _take(src, n, rng, ren, max_tokens):
    """n prompts of a source in a seeded random order, skipping filtered, empty and over-long rows."""
    rows = _rows(src)
    out = []
    for i in rng.permutation(len(rows)):
        if len(out) == n:
            break
        row = rows[int(i)]
        if any(row.get(k) != v for k, v in (src.get("where") or {}).items()):
            continue
        if any(row.get(k) == v for k, v in (src.get("where_not") or {}).items()):
            continue
        msgs = _messages(src, row, rng)
        if msgs and len(ren.ids(msgs)) <= max_tokens:
            out.append({"source": src["name"], "row": int(i), "messages": msgs})
    if len(out) < n:
        print(f"warning: {src['name']} gave {len(out)} of {n} prompts")
    return out


def _line(split, prompt, name, prof, rng):
    p = prof[name]
    effort = str(rng.choice(p["efforts"])) if p.get("efforts") else None
    return {"sample_id": f"{split}/{prompt['source']}/{prompt['row']}/{name}", "split": split,
            "source": prompt["source"], "row": prompt["row"], "messages": prompt["messages"], "profile": name,
            "thinking": bool(p["thinking"]), "effort": effort, "temperature": p["temperature"],
            "top_p": p["top_p"], "top_k": p["top_k"], "seed": int(rng.integers(1, 2**31))}


def build(config, out, model_dir):
    cfg = yaml.safe_load(Path(config).read_text())
    prof, rng, ren = cfg["profiles"], np.random.default_rng(cfg["seed"]), Renderer(model_dir)
    tsrc = cfg["transfer_source"]
    srcs = [s for s in cfg["sources"] if s["name"] != tsrc and (not s.get("files") or glob.glob(s["files"]))]
    total = sum(s["share"] for s in srcs)
    train, evl, transfer = [], [], []
    for i, s in enumerate(cfg["sources"]):
        r = np.random.default_rng([cfg["seed"], i])  # each source's draw independent of the others
        if s["name"] == tsrc:
            transfer += _take(s, cfg["transfer"], r, ren, cfg["max_prompt_tokens"])
        elif s in srcs:
            ne, nt = round(cfg["eval"] * s["share"] / total), round(cfg["train"] * s["share"] / total)
            got = _take(s, ne + nt, r, ren, cfg["max_prompt_tokens"])
            evl, train = evl + got[:ne], train + got[ne:]

    names = list(prof)
    shares = np.array([prof[n]["train"] for n in names], float)
    lines = [_line("train", p, names[rng.choice(len(names), p=shares / shares.sum())], prof, rng) for p in train]
    held = [("eval", p) for p in evl] + [("transfer", p) for p in transfer]
    for name in names:  # every held-out prompt under "all" profiles, a random subset under the others
        n = prof[name]["eval"]
        for j in sorted(range(len(held)) if n == "all" else rng.choice(len(held), min(n, len(held)), replace=False)):
            lines.append(_line(held[j][0], held[j][1], name, prof, rng))
    order = rng.permutation(len(lines))  # a prefix of a split is a fair sample of it: budgets cut it there
    lines = sorted((lines[i] for i in order), key=lambda x: ["eval", "transfer", "train"].index(x["split"]))

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    for key in ("split", "source", "profile"):
        print(key, dict(Counter(x[key] for x in lines)))
    print(f"{out}: {len(lines)} rollouts, sha256 {digest}")
    return digest


def load(path, splits=None):
    # by "\n" only: str.splitlines also breaks at U+2028 and U+0085, which json.dumps(ensure_ascii=False) leaves raw
    lines = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    return [x for x in lines if splits is None or x["split"] in splits]
