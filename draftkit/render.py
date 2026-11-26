"""Messages to the ids the mesh's server sends: the target's chat template and tokenizer, from the mesh's model dir
(models/Qwen3.8-Flash-Next-Q4_K_M/), rendered the way transformers renders chat templates."""
import json
from pathlib import Path

from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def _raise(msg):
    raise ValueError(msg)


class _Generation(Extension):
    """transformers' {% generation %} block marks assistant text for training masks; rendering keeps only its body."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class Renderer:
    def __init__(self, model_dir):
        d = Path(model_dir)
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols", _Generation])
        env.globals["raise_exception"] = _raise
        env.filters["tojson"] = lambda x, indent=None, **_: json.dumps(x, ensure_ascii=False, indent=indent)
        self.tpl = env.from_string((d / "chat_template.jinja").read_text())

    def text(self, messages, thinking=False, effort=None):
        kw = {"messages": messages, "add_generation_prompt": True, "enable_thinking": bool(thinking)}
        if thinking and effort:
            kw["reasoning_effort"] = effort
        return self.tpl.render(**kw)

    def ids(self, messages, thinking=False, effort=None):
        return self.tok.encode(self.text(messages, thinking, effort), add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)
