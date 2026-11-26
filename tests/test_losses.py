import torch

from draftkit.losses import kd_loss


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
