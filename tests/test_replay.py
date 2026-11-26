"""replay.py against a brute-force speculative loop on a toy pair of models with the mesh's sampler.

The toy target and draft are bigram models over 16 tokens (the draft a noisy copy of the target). The live loop does
what the mesh would: the draft proposes gamma tokens conditioned on its own proposals, the head draws every row from
(seed, step) and stops at the first disagreement. It must write the no-draft text, and replay on that text must count
its passes: exactly for G and A, in expectation for B and C.
"""
import numpy as np
import pytest

from draftkit import replay, sampler

VOCAB, T, K = 16, 40, 16
rng = np.random.default_rng(0)
TARGET = rng.normal(0, 2, (VOCAB, VOCAB)).astype(np.float32)
DRAFT = (TARGET + rng.normal(0, 1.2, (VOCAB, VOCAB))).astype(np.float32)
SETTINGS = {"G": (0.0, 1.0), "A": (1.0, 0.95), "B": (1.0, 0.95), "C": (0.8, 0.9)}


def cands(table, prev):
    return sampler.top_k(table[prev], K)


def draw(table, prev, rule, temp, top_p, seed, step):
    ids, lg = cands(table, prev)
    if rule == "C" and temp > 0:
        return sampler.pick_coupled(ids, sampler.dist(lg[None], K, temp, top_p)[0], seed, step)
    return sampler.pick(ids, lg, temp, top_p, seed, step)


def propose(prev, rule, temp, top_p, seed, step):
    if rule in ("G", "A"):
        return int(cands(DRAFT, prev)[0][0])
    return draw(DRAFT, prev, rule, temp, top_p, seed, step)


def no_draft(rule, seed):
    temp, top_p = SETTINGS[rule]
    text = [draw(TARGET, 0, rule, temp, top_p, seed, 0)]
    for step in range(1, T):
        text.append(draw(TARGET, text[-1], rule, temp, top_p, seed, step))
    return text


def live(rule, seed, gamma):
    """The speculative loop: (text, passes)."""
    temp, top_p = SETTINGS[rule]
    text, passes = [draw(TARGET, 0, rule, temp, top_p, seed, 0)], 0
    while len(text) < T:
        props, prev = [], text[-1]
        for i in range(gamma):
            prev = propose(prev, rule, temp, top_p, seed, len(text) + i)
            props.append(prev)
        passes += 1
        for i in range(gamma + 1):
            text.append(draw(TARGET, text[-1], rule, temp, top_p, seed, len(text)))
            if len(text) == T or i == gamma or text[-1] != props[i]:
                break
    return text, passes


def replay_acc(rule, text):
    """replay.accept on the no-draft text, with the toy models' candidates at every position."""
    temp, top_p = SETTINGS[rule]
    prev = [0] + text[:-1]
    pid, plg = zip(*(cands(TARGET, p) for p in prev))
    qid, qlg = zip(*(cands(DRAFT, p) for p in prev))
    return replay.accept(rule, np.array(pid), np.array(plg), np.array(qid), np.array(qlg), np.array(text), K, temp,
                         top_p)


@pytest.mark.parametrize("gamma", [2, 4, 8])
@pytest.mark.parametrize("rule", ["G", "A", "B", "C"])
def test_replay_counts_the_live_loop(rule, gamma):
    live_p, replay_p = [], []
    for seed in range(1, 301 if rule in "BC" else 41):
        text = no_draft(rule, seed)
        got, n = live(rule, seed, gamma)
        assert got == text  # a draft never changes the text
        P, _ = replay.passes(replay_acc(rule, text)[None], np.array([T]), gamma)
        live_p.append(n)
        replay_p.append(P[0, gamma - 1])
    if rule in "GA":
        assert live_p == pytest.approx(replay_p, abs=1e-9)
    else:
        assert np.mean(live_p) == pytest.approx(np.mean(replay_p), rel=0.03)


def test_passes_against_a_walk_and_sampling():
    r = np.random.default_rng(1)
    n = np.array([1, 2, 7, 30, 30])
    acc = r.random((5, 30))
    walk01 = (acc > 0.4).astype(float)
    P, GE = replay.passes(walk01, n, 6)
    for b in range(5):  # 0/1 acceptance: the exact walk
        for g in range(1, 7):
            k, passes, ge = 0, 0, np.zeros(g)
            while k < n[b] - 1:
                a = 0
                while a < g and k + 1 + a < n[b] and walk01[b, k + 1 + a]:
                    a += 1
                passes += 1
                ge[:a] += 1
                k += a + 1
            assert P[b, g - 1] == passes and np.array_equal(GE[b, g - 1, :g], ge)
    P, _ = replay.passes(acc, n, 6)  # probabilities: the mean of sampled runs
    sims = []
    for _ in range(4000):
        P2, _ = replay.passes((r.random(acc.shape) < acc).astype(float), n, 6)
        sims.append(P2)
    assert np.mean(sims, 0) == pytest.approx(P, rel=0.02, abs=0.02)
