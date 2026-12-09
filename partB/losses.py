"""Contrastive losses for B1, and the representation metrics the assignment asks for.

Notation (as in the assignment): a batch of N images gives 2N views. z1[i] and z2[i] are the two views of image i.
For an anchor, its other view is the positive and the remaining 2N - 2 views are the negatives.
s_ik is the cosine similarity and tau the temperature. Everything is computed in float32.
"""
import torch
import torch.nn.functional as F


def _similarities(z1, z2):
    """Cosine similarities of all 2N views [2N, 2N], and the index of each row's positive."""
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = z1.shape[0]
    pos = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return z @ z.t(), pos


def nt_xent(z1, z2, temperature):
    """NT-Xent (Chen et al., 2020): l_ij = -log exp(s_ij/tau) / sum_{k != i} exp(s_ik/tau), averaged over all 2N anchors.

    The positive is also in the denominator, so each row is a softmax over the 2N - 1 other views.
    """
    sim, pos = _similarities(z1, z2)
    logits = sim / temperature
    logits = logits.masked_fill(torch.eye(len(logits), dtype=torch.bool, device=logits.device), float("-inf"))
    return F.cross_entropy(logits, pos)


def dcl(z1, z2, temperature):
    """Decoupled contrastive loss (Yeh et al., 2022): l_i = -s_ij/tau + log sum_{k in N(i)} exp(s_ik/tau).

    The same as NT-Xent without the positive in the denominator, so the pull on the positive and the push on the
    negatives no longer scale each other. This is meant to make the loss less dependent on the batch size.
    """
    sim, pos = _similarities(z1, z2)
    logits = sim / temperature
    rows = torch.arange(len(logits), device=logits.device)
    positive = logits[rows, pos]
    not_negative = torch.eye(len(logits), dtype=torch.bool, device=logits.device)
    not_negative[rows, pos] = True  # drop the anchor itself and its positive: only the 2N - 2 negatives remain
    negatives = torch.logsumexp(logits.masked_fill(not_negative, float("-inf")), dim=1)
    return (negatives - positive).mean()


def alignment(z1, z2):
    """Mean squared distance between the two normalised views of each image (lower = positives closer)."""
    a, b = F.normalize(z1.float(), dim=1), F.normalize(z2.float(), dim=1)
    return (a - b).pow(2).sum(dim=1).mean()


def uniformity(z, t=2.0):
    """log of the mean of exp(-t ||z_i - z_k||^2) over all pairs (lower = spread more evenly over the sphere)."""
    z = F.normalize(z.float(), dim=1)
    return torch.pdist(z, p=2).pow(2).mul(-t).exp().mean().log()


def align_uniform(z1, z2, lam, t=2.0):
    """Wang & Isola (2020): alignment + lam * uniformity, the uniformity averaged over the two views."""
    return alignment(z1, z2) + lam * (uniformity(z1, t) + uniformity(z2, t)) / 2


def per_dim_std(z):
    """Mean over dimensions of the std of the normalised z across the batch. A collapse check:
    about 1/sqrt(dim) when the vectors spread over the sphere, near 0 when they all point the same way."""
    return F.normalize(z.float(), dim=1).std(dim=0).mean()


def contrastive_loss(name, z1, z2, temperature, lam, t=2.0):
    if name == "nt_xent":
        return nt_xent(z1, z2, temperature)
    if name == "dcl":
        return dcl(z1, z2, temperature)
    if name == "align_uniform":
        return align_uniform(z1, z2, lam, t)
    raise ValueError(f"Unknown loss {name!r}. Use 'nt_xent', 'dcl' or 'align_uniform'.")
