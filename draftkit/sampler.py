"""The mesh's sampler (splitmeshai internal/sample), ported, and the distributions replay needs from it.

pick() returns the token internal/sample.Pick returns for the same candidates, settings and (seed, step):
tests/test_sampler.py compares the two on vectors the Go package printed. dist() is the distribution Pick draws
from, for many rows at once. pick_coupled() is rule C's draw: a new Pick, same seed, other tokens than today.
"""
import math

import numpy as np

M64, M128 = (1 << 64) - 1, (1 << 128) - 1
PCG_MUL = (2549297995355413924 << 64) | 4865540595714422341
PCG_INC = (6364136223846793005 << 64) | 1442695040888963407


def pcg_float64(seed, step):
    """rand.New(rand.NewPCG(uint64(seed), uint64(step))).Float64() of Go's math/rand/v2."""
    state = ((((seed & M64) << 64) | (step & M64)) * PCG_MUL + PCG_INC) & M128
    hi, lo = state >> 64, state & M64
    hi ^= hi >> 32
    hi = (hi * 0xDA942042E4DD58B5) & M64
    hi ^= hi >> 48
    hi = (hi * (lo | 1)) & M64
    return ((hi << 11 & M64) >> 11) / (1 << 53)


def top_k(logits, k):
    """TopK: the k largest logits (k <= 0: all), descending, ties to the lower id; NaN never wins."""
    lg = np.asarray(logits, dtype=np.float32)
    ids = np.argsort(-lg, kind="stable")
    ids = ids[~np.isnan(lg[ids])]
    if k > 0:
        ids = ids[:k]
    return ids, lg[ids]


def pick(ids, lg, temp, top_p, seed, step):
    """Pick: greedy when temp <= 0, else a softmax at temp over the candidates (descending logit), cut to the top_p
    mass, drawn with the PCG uniform of (seed, step)."""
    if temp <= 0 or len(ids) == 1:
        return int(ids[0])
    probs = [math.exp(float(np.float32(np.float32(x - lg[0]) / np.float32(temp)))) for x in lg]
    total = sum(probs)
    if 0 < top_p < 1:
        cum = 0.0
        for i, p in enumerate(probs):
            cum += p / total
            if cum >= float(np.float32(top_p)):
                probs = probs[:i + 1]
                break
        total = sum(probs)
    r = pcg_float64(seed, step) * total
    for i, p in enumerate(probs):
        r -= p
        if r <= 0:
            return int(ids[i])
    return int(ids[len(probs) - 1])


def pick_coupled(ids, probs, seed, step):
    """Rule C: an exponential race (Gumbel-max) over a distribution, its noise the PCG uniform of
    (seed, step << 32 | id). Two distributions drawn with the same (seed, step) agree as often as they can."""
    best, arg = math.inf, None
    for i, p in zip(ids, probs):
        if p > 0:
            e = -math.log(1.0 - pcg_float64(seed, (step << 32) | int(i))) / p
            if e < best:
                best, arg = e, int(i)
    return arg


def order(ids, lg):
    """Rows of candidates sorted the way TopK leaves them: descending value, ties to the lower id."""
    o = np.lexsort((ids, -lg), axis=-1)
    return np.take_along_axis(ids, o, -1), np.take_along_axis(lg, o, -1)


def dist(lg, k, temp, top_p):
    """The distribution Pick draws from, per row. lg [N, >=k]: the candidates' logits, or log-probs, in TopK order.
    Returns [N, k]: the first k kept, softmax at temp, cut to the top_p mass as Pick cuts it, renormalised.
    temp <= 0 puts all the mass on the first."""
    lg = np.asarray(lg, np.float32)[:, :k]
    p = np.zeros(lg.shape)
    if temp <= 0:
        p[:, 0] = 1
        return p
    p = np.exp(((lg - lg[:, :1]) / np.float32(temp)).astype(np.float64))
    if 0 < top_p < 1:
        cum = np.cumsum(p, 1) / p.sum(1, keepdims=True)
        keep = np.ones(p.shape, bool)
        keep[:, 1:] = cum[:, :-1] < np.float32(top_p)
        p *= keep
    return p / p.sum(1, keepdims=True)
