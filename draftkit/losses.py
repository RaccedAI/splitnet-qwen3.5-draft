"""The distillation loss: KL and TVD between the teacher's recorded top K and the student, plus a tail bucket.

The teacher gives K probabilities per position. The rest of its mass is one tail bucket, and the student's mass
outside those K ids is the matching bucket, so both divergences stay at or below their full-vocabulary values.
kd_loss compares the raw distributions. served_loss compares what the mesh's sampler makes of them.
"""
import torch
import torch.nn.functional as F


def kd_loss(logits, top_ids, top_logp, w_kl=0.5, w_tv=0.5, w_ce=0.0, mean=True):
    """logits [N, V]: the student at the N positions that predict a recorded token.
    top_ids, top_logp [N, K]: the teacher's top K at those positions, descending. mean=False: per position."""
    logq = F.log_softmax(logits.float(), dim=-1)        # float32: bf16 is too coarse over 248,320 logits
    lq = logq.gather(-1, top_ids)                       # student log-probs on the teacher's top K
    lp = top_logp.float()
    p, q = lp.exp(), lq.exp()
    p_tail = (1 - p.sum(-1)).clamp_min(1e-6)
    q_tail = (1 - q.sum(-1)).clamp_min(1e-6)
    kl = (p * (lp - lq)).sum(-1) + p_tail * (p_tail.log() - q_tail.log())
    tv = 0.5 * ((p - q).abs().sum(-1) + (p_tail - q_tail).abs())
    ce = -lq[:, 0]                                      # the teacher's most likely token
    loss = w_kl * kl + w_tv * tv + w_ce * ce
    return loss.mean() if mean else loss


def served(vals, temp, top_p, top_k):
    """The distribution the mesh's Pick draws from (sampler.dist), per row. vals [N, K]: the candidates' logits or
    log-probs, descending; temp, top_p, top_k [N]: each row's sampler settings. The first top_k are kept, softmaxed
    at temp and cut to the top_p mass as Pick cuts it; temp <= 0 puts all the mass on the first. Which candidates
    are kept is not differentiated, their probabilities are."""
    j = torch.arange(vals.shape[1], device=vals.device)
    drop = (j >= top_k[:, None]) | ((temp[:, None] <= 0) & (j > 0))
    p = torch.softmax(((vals - vals[:, :1]) / temp.clamp_min(1e-6)[:, None]).masked_fill(drop, -torch.inf), -1)
    keep = torch.ones_like(p, dtype=torch.bool)
    keep[:, 1:] = (p.cumsum(-1)[:, :-1] < top_p[:, None]) | (top_p[:, None] >= 1)
    p = p * keep
    return p / p.sum(-1, keepdim=True)


def served_loss(logits, top_ids, top_logp, temp, top_p, top_k, eta=0.0, w_ce=0.0):
    """The loss for a mesh whose acceptance reads the draft's distribution (rules B and C), on the distribution it
    draws from. Per position the target is the teacher's recorded top K under its rollout's sampler settings (temp,
    top_p, top_k [N]): exact, since Pick draws from the top 20.
      kl  KL from that target to the student's softmax at the same temperature over the whole vocabulary, which
          also pulls the student's mass into the target's support
      tv  total variation between the target and the student's own served distribution. No coupled draw is
          accepted more often than 1 - tv; rule C's share lies between (1 - tv) / (1 + tv) and that
    On greedy text the target is the teacher's top token and the student is taken at temperature 1, so kl is that
    token's cross-entropy. The two are mixed lam * kl + (1 - lam) * tv with lam = exp(-eta * (1 - tv)) over the
    batch, not differentiated: eta 0 is KL alone, and eta 3 moves from KL to TVD as acceptance rises (LK losses,
    arXiv 2602.23881). w_ce is the weight of a third term, the cross-entropy of the target's top token at temperature
    1, and the mix keeps the rest: a large eta with w_ce 0.1 is nine parts TVD to one of that cross-entropy."""
    k = int(top_k.max())
    z, ts = logits.float(), torch.where(temp > 0, temp, torch.ones_like(temp))
    p = served(top_logp[:, :k].float(), temp, top_p, top_k)
    lq = F.log_softmax(z / ts[:, None], dim=-1).gather(-1, top_ids[:, :k])
    kl = (p * (p.clamp_min(1e-12).log() - lq)).sum(-1)
    v, i = z.topk(k, dim=-1)
    q = served(v, ts, top_p, top_k)                     # the student's own candidates i, as it would draw
    q = (q[:, None, :] * (top_ids[:, :k, None] == i[:, None, :])).sum(-1)  # its mass on each of the teacher's
    tv = 1 - torch.minimum(p, q).sum(-1)
    lam = torch.exp(-eta * (1 - tv.detach()).mean())
    loss = lam * kl + (1 - lam) * tv
    if w_ce:
        loss = (1 - w_ce) * loss + w_ce * (z.logsumexp(-1) - z.gather(-1, top_ids[:, :1])[:, 0])
    return loss.mean()
