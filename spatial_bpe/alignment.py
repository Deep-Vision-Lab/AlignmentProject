"""Differentiable monotonic segmental alignment between visual positions and BPE tokens.

    A(0,0) = 0
    A(t,k) = logaddexp( A(t-1,k) - blank_cost/g                  if position t is eligible,
                        logsumexp_d A(t-d,k-1) - C(t,d,k)/g )
    log Z  = A(T,L)

Every token takes exactly one segment and every position is consumed. Blank steps are single
positions and tokens are atomic, so each segmentation is counted once and blanks can occur
only at token boundaries or line ends. See docs/spatial_bpe_architecture.md, section 3.
"""
from __future__ import annotations

import math

import torch

from spatial_bpe.segments import full_precision, segment_embeddings

NEG_INF = -math.inf


def _dp_device(device):
    """The recurrence runs in float64. MPS has none and gave wrong path counts, so use the CPU."""
    return torch.device('cpu') if device.type == 'mps' else device


def _forward(log_match, blank_log, lengths, durations, tokens):
    """A[B,T+1,L+1]. `log_match` [B,T,N,L] or None for unit weights (path counting)."""
    b, t_max = blank_log.shape
    a = blank_log.new_full((b, t_max + 1, tokens + 1), NEG_INF)
    a[:, 0, 0] = 0.
    for t in range(1, t_max + 1):
        a[:, t] = a[:, t - 1] + blank_log[:, t - 1, None]
        n = int((durations <= t).sum())
        if n and tokens:
            previous = a[:, t - durations[:n], :-1]
            if log_match is not None:
                previous = previous + log_match[:, t - 1, :n]
            a[:, t, 1:] = torch.logaddexp(a[:, t, 1:], torch.logsumexp(previous, dim=1))
    return a, a[:, -1].gather(1, lengths[:, None])[:, 0]


def _posterior(log_match, blank_log, lengths, durations, a, log_z):
    """P(segment ending at t with duration d is matched to token k), [B,T,N,L]."""
    b, t_max, count, tokens = log_match.shape
    beta = torch.full_like(a[:, 0], NEG_INF).scatter_(1, lengths[:, None], 0.)
    betas = a.new_full((b, t_max + 1, tokens + 1), NEG_INF)
    betas[:, t_max] = beta
    index = torch.arange(count, device=a.device)
    for t in range(t_max - 1, -1, -1):
        betas[:, t] = betas[:, t + 1] + blank_log[:, t, None]
        n = int((durations <= t_max - t).sum())
        if n and tokens:
            following = betas[:, t + durations[:n], 1:] + log_match[:, t + durations[:n] - 1, index[:n]]
            betas[:, t, :-1] = torch.logaddexp(betas[:, t, :-1], torch.logsumexp(following, dim=1))
    start = torch.arange(1, t_max + 1, device=a.device)[:, None] - durations[None]
    log_p = (a[:, start.clamp_min(0), :-1] + log_match + betas[:, 1:, None, 1:]
             - log_z[:, None, None, None])
    return log_p.masked_fill((start < 0)[None, ..., None], NEG_INF).exp()


class _LogPartition(torch.autograd.Function):
    """log Z with its analytic gradient, the segment posterior. Not twice differentiable."""

    @staticmethod
    def forward(ctx, log_match, blank_log, lengths, durations, expose):
        a, log_z = _forward(log_match, blank_log, lengths, durations, log_match.shape[-1])
        ctx.expose = expose
        if expose:
            # Feasibility is checked by segmental_loss. Reuse this exact posterior
            # for positive gradients and as fixed visual assignments for negatives.
            posterior = _posterior(log_match, blank_log, lengths, durations, a, log_z)
            ctx.save_for_backward(posterior)
            ctx.mark_non_differentiable(posterior)
            return log_z, posterior
        ctx.save_for_backward(log_match, blank_log, lengths, durations, a, log_z)
        return log_z

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient, *unused):
        if ctx.expose:
            return ctx.saved_tensors[0] * gradient[:, None, None, None], None, None, None, None
        posterior = _posterior(*ctx.saved_tensors)
        # A batch may hold infeasible rows only if the caller gives them zero gradient.
        posterior = torch.nan_to_num(posterior, nan=0., posinf=0., neginf=0.)
        return posterior * gradient[:, None, None, None], None, None, None, None


def _blank_log(blank, blank_cost, temperature, dtype):
    return torch.where(blank, torch.tensor(-blank_cost / temperature, dtype=dtype, device=blank.device),
                       torch.tensor(NEG_INF, dtype=dtype, device=blank.device))


def log_path_count(blank, lengths, minimum, maximum):
    """log(number of feasible paths) per line; -inf means no valid alignment exists."""
    device = _dp_device(blank.device)
    blank, lengths = blank.to(device), lengths.to(device)
    durations = torch.arange(minimum, maximum + 1, device=device)
    with torch.no_grad():
        return _forward(None, _blank_log(blank, 0., 1., torch.float64), lengths, durations,
                        int(lengths.max()))[1]


def segmental_loss(costs, blank, lengths, *, minimum, temperature, blank_cost=0.,
                   normalization='log_mean_exp', log_count=None, return_posterior=False):
    """Per-line loss [B], divided by the token count.

    costs [B,T,N,L] with segments indexed by (end, duration); blank [B,T]; lengths [B].
    Lines must be feasible. Path-count normalization shifts the value by g*log(N)/L, which is
    independent of the costs and therefore leaves gradients unchanged.
    """
    maximum = minimum + costs.shape[2] - 1
    if normalization not in ('log_mean_exp', 'log_sum_exp'):
        raise ValueError('Unknown path normalization')
    if (lengths < 1).any() or (lengths > costs.shape[3]).any():
        raise ValueError('Every line needs between 1 and L content tokens')
    device = _dp_device(costs.device)
    blank, lengths = blank.to(device), lengths.to(device)
    if log_count is None:
        log_count = log_path_count(blank, lengths, minimum, maximum)
    log_count = log_count.to(device)
    if not torch.isfinite(log_count).all():
        raise ValueError('segmental_loss received a line without a valid alignment path')
    durations = torch.arange(minimum, maximum + 1, device=device)
    log_match = -costs.to(device).to(torch.float64) / temperature
    log_z = _LogPartition.apply(log_match, _blank_log(blank, blank_cost, temperature, torch.float64),
                                lengths, durations, return_posterior)
    if return_posterior:
        log_z, posterior = log_z
    value = -log_z if normalization == 'log_sum_exp' else log_count - log_z
    losses = (temperature * value / lengths).to(costs.dtype).to(costs.device)
    if return_posterior:
        return losses, posterior.to(device=costs.device, dtype=costs.dtype)
    return losses


SHIFTS = (-2, -1, 1, 2)


def _expected_costs(costs, posterior):
    """[B, visual occurrence, text occurrence] under the fixed positive alignment."""
    with full_precision(costs.device.type):
        return torch.bmm(posterior.detach().flatten(1, 2).transpose(1, 2).float(),
                         costs.flatten(1, 2).float())


def shifted_text_contrastive(costs, posterior, ids, lengths, temperature):
    """E6: hold visual occurrence i fixed and contrast its token against i+d.

    Each shift of the text supplies at most one competitor per occurrence.
    Positive and shifted costs use the same detached segment posterior. Only
    eligible anchors enter the line mean. Equal IDs, padding and edges are
    excluded. Counts describe eligible comparisons per shift before averaging.
    """
    expected = _expected_costs(costs, posterior)
    positive = expected.diagonal(dim1=1, dim2=2)
    i = torch.arange(ids.size(1), device=ids.device)
    j = i[:, None] + i.new_tensor(SHIFTS)
    source = j.clamp(0, ids.size(1) - 1)  # safe gather only, no clamped match
    valid = ((i[None, :, None] < lengths[:, None, None]) &
             (j[None] >= 0) & (j[None] < lengths[:, None, None]) &
             (ids[:, :, None] != ids[:, source]))
    negative = expected.gather(2, source[None].expand(len(ids), -1, -1))
    # Costs are 1 - cosine. Subtract the correct logit from every logit
    # before logsumexp, so the positive class contributes exp(0).
    relative = (positive[..., None] - negative) / temperature
    logits = torch.cat((positive.new_zeros(*positive.shape, 1),
                        relative.masked_fill(~valid, -math.inf)), dim=-1)
    per_token = torch.logsumexp(logits, dim=-1)
    anchors = valid.any(-1).sum(1)
    return per_token.sum(1) / anchors.clamp_min(1), valid.sum(1)


def shifted_negatives(costs, posterior, ids, lengths, margin):
    """Expected cost of target i on the visual segment assigned to i + offset.

    Offsets follow transcript order (positive is leftward in RTL). Use the
    original soft alignment, never re-align a shifted transcript. No gradients
    through assignment probabilities, but both compared visual scores train.
    Returns mean hinge per line and valid comparison counts per offset.
    """
    with full_precision(costs.device.type):
        # [B, source occurrence, target occurrence]. One small matrix per
        # line, with no fourfold copy of the segment lattice.
        scores = _expected_costs(costs, posterior)
        own = scores.diagonal(dim1=1, dim2=2)
        total = own.new_zeros(len(own))
        counts = []
        positions = torch.arange(ids.size(1), device=ids.device)
        for shift in SHIFTS:
            distance = abs(shift)
            valid = positions[None, distance:] < lengths[:, None]
            valid = valid & (ids[:, distance:] != ids[:, :-distance])
            correct = own[:, :-distance] if shift > 0 else own[:, distance:]
            wrong = scores.diagonal(offset=-shift, dim1=1, dim2=2)
            penalty = (margin + correct - wrong).relu()
            total = total + penalty.masked_fill(~valid, 0.).sum(1)
            counts.append(valid.sum(1))
        counts = torch.stack(counts, 1)
        return total / counts.sum(1).clamp_min(1), counts


def segment_token_costs(embeddings, targets):
    """1 - cosine for unit vectors: [B,T,N,E] x [B,L,E] -> [B,T,N,L]."""
    with full_precision(embeddings.device.type):
        return 1. - torch.einsum('btne,ble->btnl', embeddings.float(), targets.float())


def best_path(costs, blank, minimum, blank_cost=0.):
    """Minimum-cost path for one line. Returns (total cost, [(start, stop, token)]), half-open."""
    costs, blank = costs.detach().double().cpu(), blank.cpu()
    t_max, count, tokens = costs.shape
    durations = torch.arange(minimum, minimum + count)
    table = torch.full((t_max + 1, tokens + 1), math.inf, dtype=torch.float64)
    table[0, 0] = 0.
    choice = torch.zeros((t_max + 1, tokens + 1), dtype=torch.long)  # 0 blank, else duration
    for t in range(1, t_max + 1):
        if blank[t - 1]:
            table[t] = table[t - 1] + blank_cost
        n = int((durations <= t).sum())
        if n:
            value, index = (table[t - durations[:n], :-1] + costs[t - 1, :n]).min(0)
            better = value < table[t, 1:]
            table[t, 1:] = torch.where(better, value, table[t, 1:])
            choice[t, 1:] = torch.where(better, durations[index], choice[t, 1:])
    if not math.isfinite(table[-1, -1]):
        raise ValueError('No valid alignment path')
    path, t, k = [], t_max, tokens
    while t:
        d = int(choice[t, k])
        if d:
            path.append((t - d, t, k - 1))
            k -= 1
        t -= d or 1
    return float(table[-1, -1]), path[::-1]


def prepare_targets(texts, targets):
    """Encode transcripts. Lines with no content or any UNK are reported, never altered."""
    encoded, problems = [], {}
    for index, text in enumerate(texts):
        out = targets.encode(text)
        if out['unknown']:
            problems[index] = ('contains_unk', out['unknown'])
        elif not out['ids']:
            problems[index] = ('no_content', None)
        encoded.append(out)
    return encoded, problems


def alignment_loss(contextual, projection, texts, targets, blank, config):
    """Mean loss over supervisable lines and a report covering every line in the batch.

    `contextual` [B,T,D] and `blank` [B,T] are both in reading order.
    """
    encoded, problems = prepare_targets(texts, targets)
    device = contextual.device
    blank = blank.to(device) & config.allow_blanks
    keep = [i for i in range(len(texts)) if i not in problems]
    log_count = None
    if keep:
        lengths = torch.tensor([len(encoded[i]['ids']) for i in keep], device=device)
        log_count = log_path_count(blank[keep], lengths, config.segment_min, config.segment_max)
        feasible = torch.isfinite(log_count)
        for i, ok, length in zip(keep, feasible.tolist(), lengths.tolist()):
            if not ok:
                problems[i] = ('infeasible_path', dict(tokens=length, positions=blank.shape[1],
                                                       blank_positions=int(blank[i].sum())))
        keep = [i for i, ok in zip(keep, feasible.tolist()) if ok]
        lengths, log_count = lengths[feasible.to(device)], log_count[feasible]
    report = dict(lines=len(texts), used=len(keep), problems=problems)
    if not keep:  # keeps every parameter in the graph, which DDP requires
        anchor = contextual.sum() * 0. + sum(p.sum() for p in projection.parameters()) * 0.
        return anchor, dict(report, line_losses=[], used_indices=[], tokens=0)
    rows = [targets(encoded[i]['ids']) for i in keep]
    padded = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)  # padding is masked by lengths
    embeddings, _ = segment_embeddings(contextual[keep], projection, config.segment_min, config.segment_max)
    costs = segment_token_costs(embeddings, padded)
    losses = segmental_loss(costs, blank[keep], lengths,
                            minimum=config.segment_min, temperature=config.temperature,
                            blank_cost=config.blank_cost, normalization=config.path_normalization,
                            log_count=log_count, return_posterior=config.shift_weight > 0)
    if config.shift_weight > 0:
        positive, posterior = losses
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(encoded[i]['ids'], device=device) for i in keep],
            batch_first=True, padding_value=-1)
        if config.shift_mode == 'text_contrastive':
            shifted, counts = shifted_text_contrastive(costs, posterior, ids, lengths,
                                                       config.contrastive_temperature)
        else:
            shifted, counts = shifted_negatives(costs, posterior, ids, lengths, config.shift_margin)
        losses = positive + config.shift_weight * shifted
        report.update(shift_counts=counts.sum(0).tolist(), shift_sum=shifted.detach().sum().item(),
                      positive_sum=positive.detach().sum().item())
    return losses.mean(), dict(report, line_losses=losses.detach().tolist(), used_indices=keep,
                               tokens=int(lengths.sum()))
