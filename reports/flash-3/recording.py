"""What run flash-3 recorded, by split, kind of text and profile: rollouts, the tokens the target wrote, the prompt
tokens before them, how replies ended and how long they took.
    uv run python reports/flash-3/recording.py        # writes reports/flash-3/recording.json
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

RUN = Path("runs/flash-3/teacher/rollouts")
out = {}
for split in ("train", "eval", "test", "transfer"):
    n = defaultdict(lambda: [0, 0, 0])  # rollouts, reply tokens, prompt tokens
    stop, ms, shards = Counter(), 0.0, sorted((RUN / split).glob("*.parquet"))
    for f in shards:
        t = pq.read_table(f, columns=["source", "profile", "prompt_ids", "gen_ids", "stop", "ms"])
        cols = (t["source"].to_pylist(), t["profile"].to_pylist(), pc.list_value_length(t["gen_ids"]).to_pylist(),
                pc.list_value_length(t["prompt_ids"]).to_pylist())
        for s, p, g, q in zip(*cols):
            for k in (f"source/{s}", f"profile/{p}", "all"):
                n[k][0] += 1
                n[k][1] += g
                n[k][2] += q
        stop.update(t["stop"].to_pylist())
        ms += pc.sum(t["ms"]).as_py()
    row = lambda k: dict(zip(("rollouts", "tokens", "prompt_tokens"), n[k]))
    out[split] = {"shards": len(shards), **row("all"), "stop": dict(stop), "slot_hours": round(ms / 3.6e6, 1),
                  "sources": {k[7:]: row(k) for k in sorted(n) if k.startswith("source/")},
                  "profiles": {k[8:]: row(k) for k in sorted(n) if k.startswith("profile/")}}
    print(split, {k: v for k, v in out[split].items() if k not in ("sources", "profiles")}, out[split]["profiles"])
Path(__file__).with_name("recording.json").write_text(json.dumps(out, indent=1) + "\n")
