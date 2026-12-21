"""Variable-length candidate segments over contextual feature positions.

Layout: result[:, t, n] is the segment of length d = segment_min + n that ENDS at position t
(inclusive), so it covers [t-d+1, t]. It is valid when t-d+1 >= 0.
"""
from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.nn import functional as F


def full_precision(device_type):
    """Leave any ambient autocast region; a no-op where the device has no autocast."""
    supported = device_type in ('cpu', 'cuda')
    return torch.autocast(device_type, enabled=False) if supported else nullcontext()


def segment_validity(length, minimum, maximum, device=None):
    end = torch.arange(length, device=device)[:, None]
    return end + 1 >= torch.arange(minimum, maximum + 1, device=device)[None]


def segment_sums(values, minimum, maximum):
    """[B,T,D] -> [B,T,N,D] sums over every candidate, zero where invalid. Runs in float32."""
    b, t, d = values.shape
    values = values.float()
    prefix = torch.cat((values.new_zeros(b, 1, d), values.cumsum(1)), dim=1)
    durations = torch.arange(minimum, maximum + 1, device=values.device)
    start = torch.arange(1, t + 1, device=values.device)[:, None] - durations[None]
    sums = prefix[:, 1:, None] - prefix[:, start.clamp_min(0)]
    return sums.masked_fill((start < 0)[None, ..., None], 0.)


def segment_embeddings(contextual, projection, minimum, maximum):
    """Unit segment embeddings [B,T,N,E] and validity [T,N].

    The architecture pools at full width and then projects. Because mean pooling and an
    affine map commute, projecting positions first gives the same values and gradients
    using E/D of the memory. Normalization removes the 1/d of the mean.
    """
    with full_precision(contextual.device.type):
        projected = F.linear(contextual.float(), projection.weight.float(), projection.bias.float())
        embeddings = F.normalize(segment_sums(projected, minimum, maximum), dim=-1, eps=1e-8)
    return embeddings, segment_validity(contextual.shape[1], minimum, maximum, contextual.device)


def pooled_features(contextual, minimum, maximum):
    """Mean-pooled candidates before projection, [B,T,N,D]. Diagnostics and tests only."""
    durations = torch.arange(minimum, maximum + 1, device=contextual.device)
    return segment_sums(contextual, minimum, maximum) / durations[None, None, :, None]
