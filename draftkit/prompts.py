"""The prompt manifest: one JSON line per rollout (split, source, row, messages, profile and its sampler, seed).

Built once from pinned dataset revisions with a fixed seed; its sha256 names the run. Splits: train; eval, prompts of
the train sources that training never sees; test, the same for the final figure only; transfer, prompts of one source
left out of training altogether.
"""
import glob
import hashlib
import itertools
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
    return datasets.load_dataset(src["repo"], src.get("config"), split=src["split"], revision=src["revision"],
                                 data_files=src.get("data_files"))


def _json(v):
    return json.loads(v) if isinstance(v, str) else v


def _tools_system(ren, tools):
    """The system text the chat template writes for these tools: the manifest has no tools field, so they travel as
    the system message, which renders to the same text."""
    t = ren.tpl.render(messages=[{"role": "user", "content": "x"}], tools=tools, add_generation_prompt=False,
                       enable_thinking=False)
    return t[len("<|im_start|>system\n"):t.index("<|im_end|>")]


def _messages(src, row, rng, ren=None):
    """The conversation up to its first user turn (with a share multi_turn of those that have more, up to the 2nd or
    3rd, the dataset's own replies as history), or the first of the source's templates whose fields are set."""
    if src.get("messages"):
        msgs = [{"role": m["role"], "content": m["content"]} for m in _json(row[src["messages"]])
                if m["role"] != "system" or m["content"].strip()]
        users = [i for i, m in enumerate(msgs) if m["role"] == "user"]
        if not users:
            return None
        k = 0
        if src.get("multi_turn") and len(users) > 1 and rng.random() < src["multi_turn"]:
            k = int(rng.integers(1, min(3, len(users))))
        msgs = msgs[:users[k] + 1]
        if src.get("tools"):  # "field.key": the tool list, in a field that may hold JSON
            field, _, name = src["tools"].partition(".")
            tools = _json(row[field])[name] if name else _json(row[field])
            if tools:
                head = msgs.pop(0)["content"].strip() if msgs[0]["role"] == "system" else ""
                text = _tools_system(ren, tools) + ("\n\n" + head if head else "")
                msgs.insert(0, {"role": "system", "content": text})
        return msgs
    row = {k: v if isinstance(v, str) or v is None else json.dumps(v, ensure_ascii=False, default=str)
           for k, v in row.items()}
    if src.get("instructions"):
        row["instruction"] = src["instructions"][rng.integers(len(src["instructions"]))]
    for t in [src["user"]] if isinstance(src["user"], str) else src["user"]:
        if all(row.get(f) for _, f, _, _ in string.Formatter().parse(t) if f):
            return [{"role": "user", "content": t.format_map(row)}]
    return None


def _match(v, want):
    return v in want if isinstance(want, list) else v == want


def _take(src, n, rng, ren, max_tokens, keep=lambda msgs, k: True):
    """n prompts of a source in a seeded random order, skipping filtered, empty and over-long rows, and those keep
    refuses (keep sees the prompt and how many are taken)."""
    rows = _rows(src)
    out, order = [], rng.permutation(len(rows))
    if src.get("stratify"):  # round robin over a column's values, so that the largest does not crowd out the rest
        col, groups = list(rows[src["stratify"]]), {}
        for i in order:
            groups.setdefault(col[i], []).append(i)
        order = [i for rnd in itertools.zip_longest(*groups.values()) for i in rnd if i is not None]
    for i in order:
        if len(out) == n:
            break
        row = rows[int(i)]
        if any(not _match(row.get(k), v) for k, v in (src.get("where") or {}).items()):
            continue
        if any(_match(row.get(k), v) for k, v in (src.get("where_not") or {}).items()):
            continue
        msgs = _messages(src, row, rng, ren)
        if msgs and len(ren.ids(msgs)) <= max_tokens and keep(msgs, len(out)):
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


def key(messages):
    """A prompt's normalised text: what exclusion and de-duplication compare."""
    return " ".join(" ".join(m["content"] for m in messages).split()).casefold()


def _keeper(cfg):
    """keep(n_held) for _take: a source's first n_held prompts are held out. With exclude, train refuses the held-out
    prompts of an earlier manifest and held-out splits refuse those and its recorded train prompts; with dedup, no
    prompt appears twice in the manifest."""
    ex_train = ex_held = set()
    if cfg.get("exclude"):
        old = load(cfg["exclude"]["manifest"])
        ex_train = {key(x["messages"]) for x in old if x["split"] != "train"}
        ex_held = ex_train | {key(x["messages"]) for x in [x for x in old if x["split"] == "train"][
            :cfg["exclude"]["train_lines"]]}
    seen = set()

    def keeper(n_held):
        def keep(msgs, k):
            t = key(msgs)
            if t in (ex_held if k < n_held else ex_train) or (cfg.get("dedup") and t in seen):
                return False
            seen.add(t)
            return True
        return keep
    return keeper


def build(config, out, model_dir):
    cfg = yaml.safe_load(Path(config).read_text())
    prof, rng, ren = cfg["profiles"], np.random.default_rng(cfg["seed"]), Renderer(model_dir)
    tsrc = cfg["transfer_source"]
    srcs = [s for s in cfg["sources"] if s["name"] != tsrc and (not s.get("files") or glob.glob(s["files"]))]
    total = sum(s["share"] for s in srcs)
    etotal = sum(s["share"] for s in srcs if s.get("eval", True))  # eval: false leaves a source out of eval
    keeper, mx = _keeper(cfg), cfg["max_prompt_tokens"]
    train, evl, test, transfer = [], [], [], []
    for i, s in enumerate(cfg["sources"]):
        r = np.random.default_rng([cfg["seed"], i])  # each source's draw independent of the others
        if s["name"] == tsrc:
            transfer += _take(s, cfg["transfer"], r, ren, mx, keeper(cfg["transfer"]))
        elif s in srcs:
            ne = round(cfg["eval"] * s["share"] / etotal) if s.get("eval", True) else 0
            nx, nt = round(cfg.get("test", 0) * s["share"] / total), round(cfg["train"] * s["share"] / total)
            got = _take(s, ne + nx + nt, r, ren, mx, keeper(ne + nx))
            evl, test, train = evl + got[:ne], test + got[ne:ne + nx], train + got[ne + nx:]

    names = list(prof)
    shares = np.array([prof[n]["train"] for n in names], float)
    lines = [_line("train", p, names[rng.choice(len(names), p=shares / shares.sum())], prof, rng) for p in train]
    held = [("eval", p) for p in evl] + [("test", p) for p in test] + [("transfer", p) for p in transfer]
    for name in names:  # every held-out prompt under "all" profiles, a random subset under the others
        n = prof[name]["eval"]
        for j in sorted(range(len(held)) if n == "all" else rng.choice(len(held), min(n, len(held)), replace=False)):
            lines.append(_line(held[j][0], held[j][1], name, prof, rng))
    order = rng.permutation(len(lines))  # a prefix of a split is a fair sample of it: budgets cut it there
    lines = sorted((lines[i] for i in order), key=lambda x: ["eval", "test", "transfer", "train"].index(x["split"]))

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
