"""sampler.py against vectors printed by splitmeshai's internal/sample itself (tests/gen_vectors.sh)."""
import json
from pathlib import Path

import numpy as np

from draftkit import sampler

V = json.loads((Path(__file__).parent / "data/sample_vectors.json").read_text())


def test_pcg_and_pick_match_go():
    for c in V["pick"]:
        assert sampler.pcg_float64(c["seed"], c["step"]) == c["u"]
        ids, lg = np.array(c["ids"]), np.array(c["logits"], np.float32)
        assert sampler.pick(ids, lg, c["temp"], c["top_p"], c["seed"], c["step"]) == c["token"], c


def test_topk_matches_go():
    for c in V["topk"]:
        ids, _ = sampler.top_k(c["logits"], c["k"])
        assert list(ids) == (c["ids"] or []), c


def test_dist_is_what_pick_draws_from():
    """Pick's draws over many steps follow dist(): the mass outside the top_p cut is never drawn."""
    rng = np.random.default_rng(0)
    for temp, top_p in [(1.0, 0.95), (0.7, 0.8), (1.5, 1.0)]:
        lg = np.sort(rng.normal(0, 2, 20).astype(np.float32))[::-1]
        ids = np.arange(20)
        p = sampler.dist(lg[None], 20, temp, top_p)[0]
        draws = np.bincount([sampler.pick(ids, lg, temp, top_p, 7, s) for s in range(20000)], minlength=20)
        assert np.abs(draws / 20000 - p).max() < 0.012
        assert draws[p == 0].sum() == 0
