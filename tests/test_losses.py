import numpy as np
import pytest
import torch

from draftkit import sampler
from draftkit.losses import kd_loss, served_loss


def direct(logits, top_ids, top_logp, w_kl, w_tv):
    """The same top-K-plus-tail KL and TVD, one position at a time, in float64."""
    out = []
    for z, ids, lp in zip(logits.double(), top_ids, top_logp.double()):
        q_all = torch.softmax(z, -1)
        p, q = lp.exp(), q_all[ids]
        pt, qt = max(1 - p.sum().item(), 1e-6), max(1 - q.sum().item(), 1e-6)
        kl = sum(pi * (lpi - qi.log()) for pi, lpi, qi in zip(p, lp, q)) + pt * (torch.tensor(pt).log() - torch.tensor(qt).log())
        tv = 0.5 * ((p - q).abs().sum() + abs(pt - qt))
        out.append(w_kl * kl + w_tv * tv)
    return torch.stack(out).mean()


def full_vocab(logits, teacher_logits):
    p, lp = torch.softmax(teacher_logits.double(), -1), torch.log_softmax(teacher_logits.double(), -1)
    lq = torch.log_softmax(logits.double(), -1)
    return (p * (lp - lq)).sum(-1), 0.5 * (p - lq.exp()).abs().sum(-1)


def teacher(n=6, v=500, k=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(n, v, generator=g) * 3
    lp, ids = torch.log_softmax(t, -1).topk(k, -1)
    return t, ids, lp


def test_matches_a_direct_computation():
    t, ids, lp = teacher()
    s = torch.randn(t.shape, generator=torch.Generator().manual_seed(1)) * 3
    for w in [(1.0, 0.0), (0.0, 1.0), (0.5, 0.5)]:
        assert abs(kd_loss(s, ids, lp, *w).item() - direct(s, ids, lp, *w).item()) < 1e-6
    each = kd_loss(s, ids, lp, mean=False)  # per position, for token selection
    assert each.shape == (len(s),) and each.mean().item() == pytest.approx(kd_loss(s, ids, lp).item())


def test_zero_when_equal_and_never_above_the_full_vocabulary():
    for seed in range(50):
        t, ids, lp = teacher(seed=seed)
        assert kd_loss(t, ids, lp, 1.0, 0.0).abs().item() < 1e-5
        assert kd_loss(t, ids, lp, 0.0, 1.0).abs().item() < 1e-5
        s = t + torch.randn(t.shape, generator=torch.Generator().manual_seed(seed + 99)) * 2
        kl, tv = full_vocab(s, t)
        assert kd_loss(s, ids, lp, 1.0, 0.0).item() <= kl.mean().item() + 1e-6
        assert kd_loss(s, ids, lp, 0.0, 1.0).item() <= tv.mean().item() + 1e-6


def test_finite_gradients_in_bf16():
    t, ids, lp = teacher()
    s = (t * 0 - 30).bfloat16().requires_grad_()  # far from the teacher: the clamps are hit
    kd_loss(s, ids, lp, 0.5, 0.5, 0.2).backward()
    assert torch.isfinite(s.grad.float()).all()


def test_served_loss_is_taken_on_what_the_sampler_draws_from():
    """Row by row against sampler.dist, the port of the mesh's Pick: a sampled profile, the card's, and greedy."""
    t, ids, lp = teacher(n=24)
    s = (t + torch.randn(t.shape, generator=torch.Generator().manual_seed(1))).requires_grad_()
    temp, top_p = torch.tensor([1.0, 0.7, 0.0]).repeat(8), torch.tensor([0.95, 0.8, 1.0]).repeat(8)
    top_k = torch.full((24,), 20.0)
    kl, tv = [], []
    for z, i, l, T, P in zip(s.detach().double(), ids, lp, temp.tolist(), top_p.tolist()):
        p = sampler.dist(l[None].numpy(), 20, T, P)[0]  # the target as Pick draws from it
        v, j = z.topk(20)
        q = dict(zip(j.tolist(), sampler.dist(v[None].numpy(), 20, T or 1.0, P)[0]))  # greedy: the student at 1
        lq = torch.log_softmax(z / (T or 1.0), -1)[i[:20]].tolist()
        kl.append(sum(a * (np.log(a) - b) for a, b in zip(p, lq) if a > 0))
        tv.append(1 - sum(min(a, q.get(x, 0.0)) for a, x in zip(p, i[:20].tolist())))
    assert served_loss(s, ids, lp, temp, top_p, top_k, 0.0).item() == pytest.approx(np.mean(kl), abs=1e-5)
    assert served_loss(s, ids, lp, temp, top_p, top_k, 50.0).item() == pytest.approx(np.mean(tv), abs=1e-5)  # TVD alone
    assert 0.05 < np.mean(tv) < 0.95
    assert sum(x == 0 for x in sampler.dist(lp.numpy(), 20, 0.7, 0.8)[0]) > 0  # top_p does cut in these rows
    served_loss(s, ids, lp, temp, top_p, top_k, 3.0).backward()
    assert torch.isfinite(s.grad).all() and s.grad.abs().sum() > 0
    far = (t * 0 - 30).bfloat16().requires_grad_()  # every logit tied and none of the teacher's candidates drawn
    served_loss(far, ids, lp, temp, top_p, top_k, 3.0).backward()
    assert torch.isfinite(far.grad.float()).all()


def test_the_top_token_cross_entropy_takes_its_weight_from_the_mix():
    t, ids, lp = teacher(n=24)
    s = (t + torch.randn(t.shape, generator=torch.Generator().manual_seed(1))).requires_grad_()
    temp, top_p = torch.tensor([1.0, 0.7, 0.0]).repeat(8), torch.tensor([0.95, 0.8, 1.0]).repeat(8)
    args = (ids, lp, temp, top_p, torch.full((24,), 20.0))
    ce = torch.nn.functional.cross_entropy(s, ids[:, 0]).item()  # at temperature 1, whatever the row's sampler
    for eta in (0.0, 3.0, 50.0):
        mix = served_loss(s, *args, eta)
        assert torch.equal(served_loss(s, *args, eta=eta, w_ce=0.0), mix)  # no weight: the loss as it was
        got = served_loss(s, *args, eta=eta, w_ce=0.1)
        assert got.item() == pytest.approx(0.9 * mix.item() + 0.1 * ce, abs=1e-5)
    got.backward()
    assert torch.isfinite(s.grad).all() and s.grad.abs().sum() > 0
    far = (t * 0 - 30).bfloat16().requires_grad_()
    served_loss(far, *args, eta=50.0, w_ce=0.1).backward()
    assert torch.isfinite(far.grad.float()).all()
