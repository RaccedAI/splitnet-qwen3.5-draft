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
