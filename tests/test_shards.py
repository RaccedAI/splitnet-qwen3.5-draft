import numpy as np

from draftkit import shards


def test_round_trip(tmp_path):
    rows = [{"sample_id": f"eval/x/{i}/greedy", "split": "eval", "source": "x", "profile": "greedy", "seed": i,
             "prompt_ids": [1, 2, 3], "gen_ids": list(range(i + 1)), "gen_logp": [-0.5] * (i + 1),
             "top_ids": list(range(4 * (i + 1))), "top_logp": [-1.0] * (4 * (i + 1)), "stop": "eos", "ms": 1.5,
             "server_build": "b0", "teacher": "q4_k_m"} for i in range(3)]
    p = shards.path(tmp_path, "eval", 0)
    shards.write(p, rows)
    assert shards.paths(tmp_path, ["eval"]) == [p] and shards.tokens(p) == 6
    back = shards.load([p])
    assert [r["sample_id"] for r in back] == [r["sample_id"] for r in rows]
    assert back[2]["top_ids"].shape == (3, 4) and back[2]["top_ids"].dtype == np.int32
    assert np.array_equal(back[1]["gen_ids"], [0, 1])
