import json

from draftkit import prompts


def test_load_keeps_unicode_line_separators(tmp_path):
    """A prompt with U+2028 or U+0085 in its text stays one manifest line (the rehearsal's manifest had them)."""
    rows = [{"split": "train", "messages": [{"role": "user", "content": "a b c\x85d"}]},
            {"split": "eval", "messages": [{"role": "user", "content": "plain"}]}]
    p = tmp_path / "prompts.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert prompts.load(p) == rows
    assert prompts.load(p, ["eval"]) == rows[1:]


import os
from pathlib import Path

import numpy as np
import pytest
import yaml

MODEL_DIR = Path(os.environ.get("DRAFT_MODEL_DIR", Path(__file__).parents[2] / "splitmeshai/models/Qwen3.8-Flash-Next-Q4_K_M"))
needs_model = pytest.mark.skipif(not (MODEL_DIR / "tokenizer.json").exists(), reason=f"no model dir at {MODEL_DIR}")


def _conv(n):
    out = [{"role": "system", "content": " "}]
    for i in range(n):
        out += [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
    return out


def test_messages_multi_turn_keeps_the_2nd_or_3rd_user_turn():
    """multi_turn 1 cuts every conversation with more user turns at its 2nd or 3rd; an empty system message goes."""
    src = {"messages": "m", "multi_turn": 1.0}
    rng = np.random.default_rng(0)
    cuts = {len(prompts._messages(src, {"m": _conv(5)}, rng)) for _ in range(50)}
    assert cuts == {3, 5}  # u0 a0 u1, u0 a0 u1 a1 u2
    assert prompts._messages(src, {"m": _conv(1)}, rng) == [{"role": "user", "content": "u0"}]
    assert prompts._messages({"messages": "m"}, {"m": json.dumps(_conv(3))}, rng) == [{"role": "user", "content": "u0"}]


def test_take_stratifies_filters_and_keeps(monkeypatch):
    """Round robin over a column's values (each kept value gets its turn), where with a list, keep refusing."""
    data = [{"lang": lang, "q": f"q{i}"} for i, lang in enumerate(["en"] * 90 + ["ja"] * 5 + ["ko"] * 5 + ["xx"] * 10)]

    class Rows(list):
        def __getitem__(self, k):
            return [r[k] for r in self] if isinstance(k, str) else list.__getitem__(self, k)

    class Ren:
        def ids(self, msgs):
            return [0]
    monkeypatch.setattr(prompts, "_rows", lambda src: Rows(data))
    src = {"name": "s", "stratify": "lang", "where": {"lang": ["en", "ja", "ko"]}, "user": "{q}"}
    langs = lambda got: sorted(data[p["row"]]["lang"] for p in got)
    assert langs(prompts._take(src, 9, np.random.default_rng(1), Ren(), 10)) == ["en"] * 3 + ["ja"] * 3 + ["ko"] * 3
    no_ja = lambda m, k: not any(r["q"] == m[0]["content"] and r["lang"] == "ja" for r in data)
    assert langs(prompts._take(src, 12, np.random.default_rng(1), Ren(), 10, no_ja)) == ["en"] * 7 + ["ko"] * 5


@needs_model
def test_tools_render_as_the_template_writes_them():
    """Tools put into the system message render to the text the template writes from a tools argument."""
    from draftkit.render import Renderer
    ren = Renderer(MODEL_DIR)
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]
    row = {"m": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
           "meta": json.dumps({"tools": tools})}
    msgs = prompts._messages({"messages": "m", "tools": "meta.tools"}, row, np.random.default_rng(0), ren)
    for thinking, effort in [(False, None), (True, "xhigh")]:
        kw = {"reasoning_effort": effort} if effort else {}
        want = ren.tpl.render(messages=row["m"], tools=tools, add_generation_prompt=True, enable_thinking=thinking, **kw)
        assert ren.text(msgs, thinking, effort) == want


@needs_model
def test_build_splits_exclusion_and_dedup(tmp_path):
    """test and eval: false, exclusion of an earlier manifest's prompts by split, no prompt twice."""
    def write(name, texts):
        p = tmp_path / f"{name}.jsonl"
        p.write_text("".join(json.dumps({"messages": [{"role": "user", "content": t}]}) + "\n" for t in texts))
        return str(p)
    old = tmp_path / "old.jsonl"  # its held-out prompt q1 must stay out of train, its recorded train q2 out of held-out
    old.write_text("".join(json.dumps({"split": s, "messages": [{"role": "user", "content": t}]}) + "\n"
                           for s, t in [("eval", "Q1"), ("train", "q2"), ("train", "q3")]))
    prof = {"p": {"thinking": False, "temperature": 1.0, "top_p": 1.0, "top_k": 20, "train": 1.0, "eval": "all"}}
    cfg = {"seed": 1, "train": 20, "eval": 4, "test": 4, "transfer": 2, "transfer_source": "t", "max_prompt_tokens": 100,
           "exclude": {"manifest": str(old), "train_lines": 1}, "dedup": True, "profiles": prof,
           "sources": [{"name": "old", "share": 0.5, "eval": False, "messages": "messages", "files": write("a", [f"q{i}" for i in range(40)])},
                       {"name": "new", "share": 0.5, "messages": "messages", "files": write("b", [f"q{i}" for i in range(20)] +
                                                                     [f"n{i}" for i in range(40)])},
                       {"name": "t", "share": 0, "messages": "messages", "files": write("c", ["t1", "t2", "t3"])}]}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    out = tmp_path / "m.jsonl"
    prompts.build(tmp_path / "c.yaml", out, MODEL_DIR)
    lines = prompts.load(out)
    by = lambda split, src=None: [prompts.key(x["messages"]) for x in lines
                                  if x["split"] == split and src in (None, x["source"])]
    assert [len(by(s)) for s in ("train", "eval", "test", "transfer")] == [20, 4, 4, 2]
    assert by("eval", "old") == [] and len(by("test", "old")) == 2
    assert "q1" not in by("train") and "q2" not in by("eval") + by("test")
    every = by("train") + by("eval") + by("test") + by("transfer")
    assert len(every) == len(set(every))
