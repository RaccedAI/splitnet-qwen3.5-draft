"""replay.py against a brute-force speculative loop on a toy pair of models with the mesh's sampler.

The toy target and draft are bigram models over 16 tokens (the draft a noisy copy of the target). The live loop does
what the mesh would: the draft proposes gamma tokens conditioned on its own proposals, the head draws every row from
(seed, step) and stops at the first disagreement. It must write the no-draft text, and replay on that text must count
its passes: exactly for G and A, in expectation for B and C, and for C with the draft drawing at half the temperature
(C@0.5; a rule's variants share its settings).
"""
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from draftkit import replay, sampler, shards

VOCAB, T, K = 16, 40, 16
rng = np.random.default_rng(0)
TARGET = rng.normal(0, 2, (VOCAB, VOCAB)).astype(np.float32)
DRAFT = (TARGET + rng.normal(0, 1.2, (VOCAB, VOCAB))).astype(np.float32)
SETTINGS = {"G": (0.0, 1.0), "A": (1.0, 0.95), "B": (1.0, 0.95), "C": (0.8, 0.9)}


def cands(table, prev):
    return sampler.top_k(table[prev], K)


def draw(table, prev, rule, temp, top_p, seed, step):
    ids, lg = cands(table, prev)
    if rule[0] == "C" and temp > 0:
        return sampler.pick_coupled(ids, sampler.dist(lg[None], K, temp, top_p)[0], seed, step)
    return sampler.pick(ids, lg, temp, top_p, seed, step)


def propose(prev, rule, temp, top_p, seed, step):
    if rule in ("G", "A"):
        return int(cands(DRAFT, prev)[0][0])
    return draw(DRAFT, prev, rule, temp * float(rule.partition("@")[2] or 1), top_p, seed, step)


def no_draft(rule, seed):
    temp, top_p = SETTINGS[rule[0]]
    text = [draw(TARGET, 0, rule, temp, top_p, seed, 0)]
    for step in range(1, T):
        text.append(draw(TARGET, text[-1], rule, temp, top_p, seed, step))
    return text


def live(rule, seed, gamma):
    """The speculative loop: (text, passes)."""
    temp, top_p = SETTINGS[rule[0]]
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
    temp, top_p = SETTINGS[rule[0]]
    prev = [0] + text[:-1]
    pid, plg = zip(*(cands(TARGET, p) for p in prev))
    qid, qlg = zip(*(cands(DRAFT, p) for p in prev))
    return replay.accept(rule, np.array(pid), np.array(plg), np.array(qid), np.array(qlg), np.array(text), K, temp,
                         top_p)


@pytest.mark.parametrize("gamma", [2, 4, 8])
@pytest.mark.parametrize("rule", ["G", "A", "B", "C", "C@0.5"])
def test_replay_counts_the_live_loop(rule, gamma):
    live_p, replay_p = [], []
    for seed in range(1, 301 if rule[0] in "BC" else 41):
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


def test_rule_c_at_a_ratio_of_the_temperature():
    """C@1 is rule C, and C@0 is rule A: the draft's whole mass is on its top token. The ratios are asked for by name,
    of sampled text only, and nobody gets them unasked."""
    for seed in range(1, 41):
        text = no_draft("C", seed)
        assert np.array_equal(replay_acc("C@1", text), replay_acc("C", text))
        assert replay_acc("C@0", text) == pytest.approx(replay_acc("A", text), abs=1e-12)
    assert replay.C_AT == ["C@0.3", "C@0.4", "C@0.5", "C@0.6", "C@0.7", "C@0.8"]
    assert replay.rules(0.7) == ["A", "B", "C"] and replay.rules(0.7, replay.C_AT) == ["A", "B", "C"] + replay.C_AT
    assert replay.rules(0, replay.C_AT) == ["G"]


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


@pytest.mark.skipif("GGUF_BF16" not in os.environ, reason="GGUF_BF16=<a bf16 export of the stock draft> and LLAMA_CPP="
                    "<the llama.cpp that made it>: a minute, with the model and run flash-1's rollouts on this machine")
def test_a_gguf_proposes_what_its_checkpoint_does():
    """llama.cpp over the stock draft's bf16 file against PyTorch over its weights, on recorded rollouts: the same
    tokens in, so the same top token out but at near ties (99.76% of 24,158 positions on 2026-12-04, the logits 0.012
    apart). A token added, or a position off by one, would leave a few percent."""
    cfg = yaml.safe_load(Path("configs/train.flash3.yaml").read_text())
    rows = shards.load(shards.paths("runs/flash-1/teacher/rollouts", ["eval"]))[:8]
    g = replay.draft_topk(replay.load_draft(os.environ["GGUF_BF16"]), rows, 20)
    p = replay.draft_topk(replay.load_draft(cfg["model"], cfg["revision"]), rows, 20)
    same = np.concatenate([a[0][:, 0] == b[0][:, 0] for a, b in zip(g, p)])
    assert len(same) == sum(len(r["gen_ids"]) for r in rows) and same.mean() > 0.99
    assert np.abs(np.concatenate([a[1][:, 0] - b[1][:, 0] for a, b in zip(g, p)])[same]).mean() < 0.05
