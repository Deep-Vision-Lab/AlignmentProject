"""Monotonic Soft-DTW between feature positions and BPE tokens, batched and compiled.

Every supervised position i = 0..T-1 (reading order) gets exactly one token j = 0..L-1, every token
gets at least one position, and order is preserved:

    D(0,0) = C(0,0);   D(0,j>0) = inf
    D(i,j) = C(i,j) + softmin_g( D(i-1,j),  D(i-1,j-1) )          stay on the token, or advance
    softmin_g(a,b) = -g log(exp(-a/g) + exp(-b/g))
    total  = D(T-1,L-1)

This is dtw.soft_dtw with the horizontal move removed (dtw.py disables it whenever T >= L) and
without its constant vertical penalty, which adds 0.05*(T-L) to the value and nothing to the
gradient; tests compare the two. The gradient dtotal/dC is the expected alignment occupancy.
"""

from __future__ import annotations

import numpy as np
import torch
from numba import njit


@njit(cache=False)
def _soft(costs, gamma):
    t, l = costs.shape
    a = np.full((t, l), np.inf)
    stay = np.zeros((t, l))  # probability of having stayed on the same token
    a[0, 0] = costs[0, 0]
    for i in range(1, t):
        for j in range(min(i + 1, l)):
            up = a[i - 1, j]
            diagonal = a[i - 1, j - 1] if j else np.inf
            low = min(up, diagonal)
            if low == np.inf:
                continue
            p = np.exp(-(up - low) / gamma)
            q = np.exp(-(diagonal - low) / gamma)
            a[i, j] = costs[i, j] + low - gamma * np.log(p + q)
            stay[i, j] = p / (p + q)
    occupancy = np.zeros((t, l))
    occupancy[t - 1, l - 1] = 1.0
    for i in range(t - 1, 0, -1):
        for j in range(min(i + 1, l)):
            e = occupancy[i, j]
            if e != 0.0:
                occupancy[i - 1, j] += e * stay[i, j]
                if j:
                    occupancy[i - 1, j - 1] += e * (1.0 - stay[i, j])
    return a[t - 1, l - 1], occupancy


@njit(cache=False)
def viterbi(costs):
    """Cheapest monotonic assignment: token index of every position. Needs T >= L."""
    t, l = costs.shape
    a = np.full((t, l), np.inf)
    advanced = np.zeros((t, l), np.bool_)
    a[0, 0] = costs[0, 0]
    for i in range(1, t):
        for j in range(min(i + 1, l)):
            best = a[i - 1, j]
            if j and a[i - 1, j - 1] < best:
                best = a[i - 1, j - 1]
                advanced[i, j] = True
            a[i, j] = costs[i, j] + best
    path = np.zeros(t, np.int64)
    j = l - 1
    for i in range(t - 1, -1, -1):
        path[i] = j
        if advanced[i, j]:
            j -= 1
    return path


def position_prior(t, l, weight):
    """dtw.effective_costs: a weak preference for the diagonal, independent of the network."""
    if weight <= 0 or t < 2 or l < 2:
        return np.zeros((t, l))
    return weight * np.abs(np.linspace(0, 1, t)[:, None] - np.linspace(0, 1, l)[None])


class _SoftDTW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, costs, lengths, tokens, gamma, prior):
        c = costs.detach().double().cpu().numpy()
        totals, occupancy = np.zeros(len(c)), np.zeros(c.shape)
        for b, (t, l) in enumerate(zip(lengths, tokens)):
            totals[b], occupancy[b, :t, :l] = _soft(c[b, :t, :l] + position_prior(t, l, prior), gamma)
        # Negligible shares would become denormal gradients, which stall CPU arithmetic.
        occupancy[occupancy < 1e-8] = 0.0
        ctx.occupancy = torch.from_numpy(occupancy).to(costs.device, costs.dtype)
        return torch.from_numpy(totals).to(costs.device, costs.dtype)

    @staticmethod
    def backward(ctx, gradient):
        return ctx.occupancy * gradient[:, None, None], None, None, None, None


def soft_dtw_totals(costs, lengths, tokens, gamma, prior):
    """costs [B,T,L] padded; lengths and tokens are lists with T_b >= L_b >= 1. Returns [B]."""
    if any(l < 1 or t < l for t, l in zip(lengths, tokens)):
        raise ValueError("Every line needs at least one position per token")
    return _SoftDTW.apply(costs, lengths, tokens, gamma, prior)


def sequence_loss(cosine, valid, rows, tokens, temperature, gamma, prior):
    """Sum of Soft-DTW totals and the number of aligned positions; the caller divides.

    cosine [B,T,126] to the whole codebook; rows [B,Lmax] holds each line's token codebook rows.
    Cost = -log softmax(cosine/temperature)[token], the same per-position term cross entropy uses.
    Only `valid` positions (ink) and the ordered token list are read.
    """
    log_p = torch.log_softmax(cosine.float() / temperature, dim=-1)
    where = [torch.nonzero(v).flatten() for v in valid]
    lengths, tokens = [len(w) for w in where], [int(n) for n in tokens]
    usable = [b for b in range(len(where)) if lengths[b] >= tokens[b] >= 1]
    if not usable:
        return cosine.sum() * 0.0, 0, len(where)
    costs = log_p.new_zeros(len(usable), max(lengths[b] for b in usable), max(tokens[b] for b in usable))
    for i, b in enumerate(usable):
        costs[i, : lengths[b], : tokens[b]] = -log_p[b][where[b]][:, rows[b, : tokens[b]]]
    totals = soft_dtw_totals(costs, [lengths[b] for b in usable], [tokens[b] for b in usable], gamma, prior)
    return totals.sum(), sum(lengths[b] for b in usable), len(where) - len(usable)
