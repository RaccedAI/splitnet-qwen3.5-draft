"""render.py gives the ids transformers' apply_chat_template gives, on the mesh's model dir of the target."""
import os
from pathlib import Path

import pytest

MODEL_DIR = Path(os.environ.get("DRAFT_MODEL_DIR", Path(__file__).parents[2] / "splitmeshai/models/Qwen3.8-Flash-Next-Q4_K_M"))
pytestmark = pytest.mark.skipif(not (MODEL_DIR / "tokenizer.json").exists(), reason=f"no model dir at {MODEL_DIR}")

CASES = [
    ([{"role": "user", "content": "What is 17 * 23?"}], False, None),
    ([{"role": "system", "content": "Answer in French."}, {"role": "user", "content": "Où est la gare ?\n\nMerci."}], False, None),
    ([{"role": "user", "content": "Write a haiku about rain."}], True, "low"),
    ([{"role": "user", "content": "def f(x):\n    return x  # what does this do?"}], True, None),
]


@pytest.mark.parametrize("messages,thinking,effort", CASES)
def test_same_ids_as_transformers(messages, thinking, effort):
    transformers = pytest.importorskip("transformers")
    from draftkit.render import Renderer
    tok = transformers.AutoTokenizer.from_pretrained(MODEL_DIR)
    kw = {"reasoning_effort": effort} if effort else {}
    want = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=thinking, tokenize=False, **kw)
    r = Renderer(MODEL_DIR)
    assert r.text(messages, thinking, effort) == want
    assert r.ids(messages, thinking, effort) == tok(want, add_special_tokens=False)["input_ids"]
