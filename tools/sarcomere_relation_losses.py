"""Exploratory PU and subtype-balanced weak relation losses.

PU risk follows Kiryo et al., NeurIPS 2017, using logistic loss and beta=0.
Label-selection bias and an estimated prior prevent an unbiasedness claim here.
"""
import torch
from torch.nn import functional as F


def pu_risk(logits, positive, prior):
    """Whole-image U sample is marginal; do not label unknown pixels negative."""
    if not 0 < prior < 1 or positive.shape != logits.shape:
        raise ValueError('Matching positive mask and prior in (0,1) required')
    if not positive.any():
        return logits.sum()*0
    positive_risk = prior*F.softplus(-logits[positive]).mean()
    negative_risk = F.softplus(logits).mean()-prior*F.softplus(logits[positive]).mean()
    return positive_risk+torch.clamp(negative_risk, min=0)


def pair_subtypes(ids, offsets, ignore=65535):
    """0=same foreground, 1=different foreground IDs, 2=foreground/background."""
    if ids.ndim != 3:
        raise ValueError('Batch of 2D IDs required')
    b, h, w = ids.shape
    result = torch.full((b,len(offsets),h,w), -1, dtype=torch.int8, device=ids.device)
    for k, (dy,dx) in enumerate(offsets):
        if dy < 0 or dx < 0:
            raise ValueError('This pilot expects nonnegative offsets')
        if dy >= h or dx >= w:
            continue
        a, z = ids[:, :h-dy, :w-dx], ids[:, dy:, dx:]
        valid = (a != ignore)&(z != ignore)&((a > 0)|(z > 0))
        group = result[:,k,:h-dy,:w-dx]
        group[valid&(a == z)] = 0
        group[valid&(a > 0)&(z > 0)&(a != z)] = 1
        group[valid&((a == 0)|(z == 0))] = 2
    return result


def subtype_affinity_loss(logits, truth, valid, groups):
    if logits.shape != truth.shape or valid.shape != logits.shape or groups.shape != logits.shape:
        raise ValueError('Matching affinity tensors required')
    pixel_loss = F.binary_cross_entropy_with_logits(logits,truth,reduction='none')
    channels = []
    for c in range(logits.shape[1]):
        terms = [pixel_loss[:,c][valid[:,c]&(groups[:,c] == group)].mean()
                 for group in [0,1,2] if (valid[:,c]&(groups[:,c] == group)).any()]
        if terms:
            channels.append(torch.stack(terms).mean())
    return torch.stack(channels).sum()*.1 if channels else logits.sum()*0
