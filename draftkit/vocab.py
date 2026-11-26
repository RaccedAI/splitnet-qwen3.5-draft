"""Token tables id for id: two GGUFs (G0: the target's and the draft's must be equal), or a Hugging Face tokenizer.json
(a directory) against a GGUF, whose table may run on past the tokenizer's with padding entries."""
import json
from pathlib import Path

from gguf import GGUFReader


def tokens(path):
    p = Path(path)
    if p.is_dir():
        t = json.loads((p / "tokenizer.json").read_text())
        vocab = {**t["model"]["vocab"], **{a["content"]: a["id"] for a in t["added_tokens"]}}
        out = [None] * (max(vocab.values()) + 1)
        for s, i in vocab.items():
            out[i] = s
        return out
    f = GGUFReader(str(p)).fields["tokenizer.ggml.tokens"]  # in the first shard of a split file
    return [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]


def compare(a, b):
    ta, tb = tokens(a), tokens(b)
    diff = [i for i in range(min(len(ta), len(tb))) if None not in (ta[i], tb[i]) and ta[i] != tb[i]]
    strict = not (Path(a).is_dir() or Path(b).is_dir())
    return {"a": str(a), "b": str(b), "tokens_a": len(ta), "tokens_b": len(tb), "differ": len(diff),
            "first": [[i, ta[i], tb[i]] for i in diff[:5]], "equal": not diff and (len(ta) == len(tb) or not strict)}
