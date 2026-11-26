"""The distillation loss: KL and TVD between the teacher's recorded top K and the student, plus a tail bucket.

The teacher gives K probabilities per position. The rest of its mass is one tail bucket, and the student's mass
outside those K ids is the matching bucket, so both divergences stay at or below their full-vocabulary values.
"""
import torch
import torch.nn.functional as F


def kd_loss(logits, top_ids, top_logp, w_kl=0.5, w_tv=0.5, w_ce=0.0):
    """logits [N, V]: the student at the N positions that predict a recorded token.
    top_ids, top_logp [N, K]: the teacher's top K at those positions, descending."""
    logq = F.log_softmax(logits.float(), dim=-1)        # float32: bf16 is too coarse over 248,320 logits
    lq = logq.gather(-1, top_ids)                       # student log-probs on the teacher's top K
    lp = top_logp.float()
    p, q = lp.exp(), lq.exp()
    p_tail = (1 - p.sum(-1)).clamp_min(1e-6)
    q_tail = (1 - q.sum(-1)).clamp_min(1e-6)
    kl = (p * (lp - lq)).sum(-1) + p_tail * (p_tail.log() - q_tail.log())
    tv = 0.5 * ((p - q).abs().sum(-1) + (p_tail - q_tail).abs())
    ce = -lq[:, 0]                                      # the teacher's most likely token
    return (w_kl * kl + w_tv * tv + w_ce * ce).mean()
