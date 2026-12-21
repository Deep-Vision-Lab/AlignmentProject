"""Exact image-to-image segmental matcher. It receives visual embeddings only, never text.

For segments of lengths d and e ending at i and j:

    match(d,e) = (cos(gA,gB) - tau) * (d+e)/2 - rho
    I(i,j) = max( I(i-1,j) - gapA_i, I(i,j-1) - gapB_j,
                  max_{d,e} max(I(i-d,j-e), O(i-d,j-e) - kappa) + match(d,e) )
    O(i,j) = max( O(i-1,j), O(i,j-1), I(i,j) ),  O = 0 on both borders

I is "inside a region", O is "outside". The answer is O(TA,TB): the best set of monotonic,
non-overlapping regions, each paying kappa. Every segment pair within the length bounds is
scored; nothing is pruned. A segment may absorb a few unrelated positions at a region edge,
because mean pooling dilutes slowly: 2 stray positions on 10 matching ones still give cosine .98. Work is O(TA*TB*N^2*E); memory per row is O(TB*N^2).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class MatchSettings:
    """Decision settings. The defaults are uncalibrated; tune them on validation pairs."""
    similarity_threshold: float = .5   # tau: cosine that earns nothing
    segment_penalty: float = 1.        # rho: cost per matched segment pair, in positions
    region_penalty: float = 8.         # kappa: score a region must exceed, in positions
    gap_cost: float = .5               # per skipped written position inside a region
    blank_gap_cost: float = .05        # per skipped background position inside a region
    segment_min: int = 1
    segment_max: int = 64

    def __post_init__(self):
        if min(self.segment_penalty, self.region_penalty, self.gap_cost, self.blank_gap_cost) < 0:
            raise ValueError('Penalties must be nonnegative')
        if not -1 <= self.similarity_threshold < 1 or not 1 <= self.segment_min <= self.segment_max:
            raise ValueError('Invalid similarity threshold or segment bounds')


@dataclass
class Match:
    score: float
    regions: list = field(default_factory=list)
    # each region: score, a=(start,stop), b=(start,stop), segments=[(a0,a1,b0,b1,cosine)]


def _ends(embeddings, minimum):
    """[T,N,E] segments by end position plus their durations."""
    return embeddings, torch.arange(minimum, minimum + embeddings.shape[1], device=embeddings.device)


@torch.no_grad()
def match_lines(embeddings_a, embeddings_b, blank_a, blank_b, settings=MatchSettings()):
    """Embeddings [T,N,E] from `segment_embeddings`, blanks [T]; all in reading order."""
    s = settings
    if embeddings_a.device.type == 'mps':  # MPS has no cummax; the result is identical on CPU
        embeddings_a, embeddings_b = embeddings_a.cpu(), embeddings_b.cpu()
    device = embeddings_a.device
    count = s.segment_max - s.segment_min + 1
    if embeddings_a.shape[1] != count or embeddings_b.shape[1] != count:
        raise ValueError('Embeddings must hold exactly the segment lengths in the settings')
    a, durations = _ends(embeddings_a.float(), s.segment_min)
    b, _ = _ends(embeddings_b.float(), s.segment_min)
    ta, tb, n = len(a), len(b), count
    gap = lambda blank: torch.where(blank.to(device), s.blank_gap_cost, s.gap_cost).float()
    gap_a, gap_b = gap(blank_a), gap(blank_b)
    gap_total = torch.cat((gap_b.new_zeros(1), gap_b.cumsum(0)))
    inside = torch.full((ta + 1, tb + 1), -torch.inf, device=device)
    outside = torch.zeros((ta + 1, tb + 1), device=device)
    move = torch.zeros((ta + 1, tb + 1), dtype=torch.long, device=device)  # -1 skip A, -2 skip B, else pair code
    opened = torch.zeros((ta + 1, tb + 1), dtype=torch.bool, device=device)
    weight = (durations[:, None] + durations[None]).float() / 2  # [N,N]
    offset = weight * s.similarity_threshold + s.segment_penalty
    j_start = torch.arange(1, tb + 1, device=device)[:, None] - durations[None]  # [TB,N]
    j_valid, j_start = j_start >= 0, j_start.clamp_min(0)
    flat_b = b.reshape(tb * n, -1)
    for i in range(1, ta + 1):
        k = int((durations <= i).sum())
        best = torch.full((tb,), -torch.inf, device=device)
        code = torch.zeros(tb, dtype=torch.long, device=device)
        starts_open = torch.zeros(tb, dtype=torch.bool, device=device)
        if k:
            rows = i - durations[:k]
            fresh = outside[rows] - s.region_penalty
            base = torch.maximum(inside[rows], fresh)               # [k,TB+1]
            score = (a[i - 1, :k] @ flat_b.T).view(k, tb, n)         # cosine
            score.mul_(weight[:k, None]).sub_(offset[:k, None])
            score.add_(base[:, j_start]).masked_fill_(~j_valid[None], -torch.inf)
            best, code = score.permute(1, 0, 2).reshape(tb, k * n).max(1)
            row, column = i - durations[code // n], (torch.arange(1, tb + 1, device=device) - durations[code % n])
            starts_open = (outside[row, column.clamp_min(0)] - s.region_penalty) > inside[row, column.clamp_min(0)]
        skip_a = inside[i - 1, 1:] - gap_a[i - 1]
        value = torch.maximum(best, skip_a)
        choice = torch.where(best >= skip_a, code, torch.full_like(code, -1))
        # Skips along B: I(i,j) = max_{j'<=j} value(j') - gaps(j'+1..j)
        lifted = value + gap_total[1:]
        running, origin = lifted.cummax(0)
        here = torch.arange(tb, device=device)
        inside[i, 1:] = torch.where(origin == here, value, running - gap_total[1:])
        move[i, 1:] = torch.where(origin == here, choice, torch.full_like(choice, -2))
        opened[i, 1:] = starts_open
        outside[i, 1:] = torch.maximum(outside[i - 1, 1:], inside[i, 1:]).cummax(0).values
    return _trace(a, b, inside.cpu(), outside.cpu(), move.cpu(), opened.cpu(), n, s)


def _trace(a, b, inside, outside, move, opened, n, s):
    result = Match(float(outside[-1, -1]))
    i, j = outside.shape[0] - 1, outside.shape[1] - 1
    while i and j and outside[i, j] > 0:
        if outside[i, j] == outside[i - 1, j]:
            i -= 1
            continue
        if outside[i, j] == outside[i, j - 1]:
            j -= 1
            continue
        end_value, segments = float(inside[i, j]), []
        while True:
            step = int(move[i, j])
            if step == -1:
                i -= 1
            elif step == -2:
                j -= 1
            else:
                d, e = step // n + s.segment_min, step % n + s.segment_min
                cosine = float(a[i - 1, d - s.segment_min] @ b[j - 1, e - s.segment_min])
                segments.append((i - d, i, j - e, j, cosine))
                begins = bool(opened[i, j])
                i, j = i - d, j - e
                if begins:
                    break
        segments.reverse()
        # The region's own gain; `outside` here is the best total before it opened.
        result.regions.append(dict(
            score=end_value - float(outside[i, j]) + s.region_penalty,
            a=(segments[0][0], segments[-1][1]), b=(segments[0][2], segments[-1][3]), segments=segments))
    result.regions.reverse()
    return result
