"""Optional domain-adversarial loss on valid, ink-bearing visual windows."""
import math

import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coefficient):
        ctx.coefficient = float(coefficient)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.coefficient * gradient, None


def reverse_gradient(x, coefficient):
    return _Reverse.apply(x, coefficient)


def grl_coefficient(config, progress):
    p = min(1., max(0., float(progress)))
    schedule = config.font_grl_schedule
    factor = 1. if schedule == 'constant' else p if schedule == 'linear' else 2. / (1. + math.exp(-10. * p)) - 1.
    return config.font_grl_lambda * factor


def feature_sources(config):
    if config.font_feature_source == 'disabled':
        return ()
    if config.font_feature_source == 'both':
        return ('local', 'context')
    return ('local', 'fused') if config.font_feature_source == 'local_fused' else (config.font_feature_source,)


def eligible_font_windows(output, config, ink_pixels=None):
    """Shared physical-window rule for ordinary and reversed font heads."""
    token_valid = output['token_valid']
    valid = token_valid & (output['space_confidence'] < config.font_blank_confidence)
    if ink_pixels is not None:
        if len(ink_pixels) != len(token_valid):
            raise ValueError('One physical ink-count row is required per line')
        physical = output['physical_window_indices']
        for line, row in enumerate(ink_pixels):
            if row is None:
                continue
            counts = torch.as_tensor(row, device=valid.device)
            indices = physical[line, token_valid[line]]
            if (indices < 0).any() or (indices >= len(counts)).any():
                raise ValueError('Physical window index disagrees with ink metadata')
            valid[line, token_valid[line]] |= counts[indices] >= config.font_min_ink_pixels
    return valid & token_valid


def font_adversarial_loss(output, domain_ids, config, progress, *, distributed=False,
                          ink_pixels=None):
    """Head minimizes CE; GRL reverses feature gradients exactly once.

    PAD and nearly blank windows are excluded. A sparse but real ink trace
    (at least ``font_min_ink_pixels`` foreground pixels, including dots) is retained. The loss is
    a macro average: windows per line, lines per domain, then domains.
    """
    token_valid = output['token_valid']
    valid = eligible_font_windows(output, config, ink_pixels)
    labels = torch.as_tensor(domain_ids, device=valid.device, dtype=torch.long)
    if labels.shape != (valid.shape[0],):
        raise ValueError('One domain ID is required for each image line')
    domain_count = len(config.font_domain_names.split(','))
    if labels.numel() and labels.max() >= domain_count:
        raise ValueError('Domain ID outside training vocabulary')
    valid = valid & (labels[:, None] >= 0)
    coefficient = grl_coefficient(config, progress)
    correct = torch.zeros(domain_count, device=valid.device)
    totals = torch.zeros_like(correct)
    included = torch.zeros_like(correct)
    excluded_blank = torch.zeros_like(correct)
    excluded_pad = torch.zeros_like(correct)
    line_counts = torch.zeros_like(correct)
    line_loss_sums = torch.zeros_like(correct)
    for domain in range(domain_count):
        rows = labels == domain
        included[domain] = valid[rows].sum()
        excluded_blank[domain] = (token_valid[rows] & ~valid[rows]).sum()
        excluded_pad[domain] = (~token_valid[rows]).sum()
        line_counts[domain] = (valid[rows].sum(-1) > 0).sum()
    global_line_counts = line_counts.clone()
    if distributed:
        dist.all_reduce(global_line_counts)
    active_domains = int((global_line_counts > 0).sum().item())
    world = dist.get_world_size() if distributed else 1
    sources = feature_sources(config)
    head_weights = {source: (config.font_local_head_weight if source == 'local' else
                             config.font_context_head_weight if source == 'context' else 1.)
                    for source in sources}
    per_head = []
    for source in sources:
        full_logits = output['font_logits'][source]
        weight = head_weights[source]
        domain_terms = []
        for domain in range(domain_count):
            rows = (labels == domain).nonzero(as_tuple=True)[0]
            line_terms = []
            for line in rows.tolist():
                if not valid[line].any():
                    continue
                logits = full_logits[line, valid[line]].float()
                target = torch.full((len(logits),), domain, device=logits.device, dtype=torch.long)
                line_terms.append(F.cross_entropy(logits, target))
                totals[domain] += weight * len(logits)
                correct[domain] += weight * (logits.argmax(-1) == domain).sum()
            if line_terms:
                summed = torch.stack(line_terms).sum()
                line_loss_sums[domain] += weight * summed.detach()
                domain_terms.append(summed * (world / global_line_counts[domain].clamp_min(1)))
        head_loss = sum(domain_terms, full_logits.sum() * 0) / max(active_domains, 1)
        per_head.append(head_loss * weight)
    if not per_head:
        raise ValueError('Font adversarial loss requires an enabled classifier head')
    local_loss = (torch.stack(per_head).mean() if config.font_feature_source == 'local_fused'
                  else torch.stack(per_head).sum())
    if config.font_feature_source == 'local_fused':
        line_loss_sums /= len(per_head)
    normalizer = sum(head_weights.values())
    correct /= normalizer
    totals /= normalizer
    return config.font_loss_weight * local_loss, dict(
        line_loss_sums=line_loss_sums.detach(), line_counts=line_counts.detach(),
        included=included.detach(), excluded_blank=excluded_blank.detach(),
        excluded_pad=excluded_pad.detach(), count=int(included.sum().item()),
        correct=correct.detach(), totals=totals.detach(), coefficient=coefficient)


def disentangled_font_loss(output, domain_ids, config, progress, *, distributed=False):
    """Independent ordinary/font-reversed CE, macro averaged over lines then domains.

    Window heads average eligible windows within each line. Line heads classify
    the model's masked mean once. The DDP factor compensates for DDP's gradient
    averaging using global eligible-line counts, even if a rank has no windows.
    """
    eligible = output['font_eligible']
    if eligible is None:
        raise ValueError('Disentangled font loss requires the model eligibility mask')
    labels = torch.as_tensor(domain_ids, device=eligible.device, dtype=torch.long)
    if labels.shape != (len(eligible),):
        raise ValueError('One domain label is required per original image line')
    names = config.font_domain_names.split(',')
    if ((labels >= len(names)) | (labels < -1)).any():
        raise ValueError('Domain ID outside saved training vocabulary')
    eligible = eligible & (labels[:, None] >= 0)
    count = len(names)
    line_counts = torch.stack([((labels == d) & eligible.any(-1)).sum() for d in range(count)]).float()
    global_counts = line_counts.clone()
    if distributed:
        dist.all_reduce(global_counts)
    active = int((global_counts > 0).sum().item())
    world = dist.get_world_size() if distributed else 1
    all_stats = {}
    weighted = []
    for head, level, weight in (
            ('normal', config.normal_font_level, config.normal_font_weight),
            ('adversarial', config.adversarial_font_level, config.adversarial_font_weight)):
        if head not in output['disentangled_font_logits']:
            continue
        logits = output['disentangled_font_logits'][head].float()
        sums = torch.zeros(count, device=eligible.device)
        correct = torch.zeros_like(sums)
        totals = torch.zeros_like(sums)
        terms = []
        for domain in range(count):
            local_terms = []
            for line in ((labels == domain) & eligible.any(-1)).nonzero(as_tuple=True)[0].tolist():
                selected = logits[line, eligible[line]] if level == 'window' else logits[line:line+1]
                target = torch.full((len(selected),), domain, device=selected.device, dtype=torch.long)
                ce = F.cross_entropy(selected, target)
                local_terms.append(ce)
                sums[domain] += ce.detach()
                correct[domain] += (selected.argmax(-1) == domain).sum().detach()
                totals[domain] += len(selected)
            if local_terms:
                terms.append(torch.stack(local_terms).sum() * world / global_counts[domain].clamp_min(1))
        # Retain an autograd edge to this head on ranks without eligible lines.
        head_loss = (sum(terms, logits.sum() * 0) / max(active, 1))
        weighted.append(weight * head_loss)
        all_stats[head] = dict(loss_sums=sums.detach(), line_counts=line_counts.detach(),
                               correct=correct.detach(), totals=totals.detach(),
                               weight=weight, level=level)
    zero = output['character'].sum() * 0
    loss = sum(weighted, zero)
    included = torch.stack([eligible[labels == d].sum() for d in range(count)]).float()
    excluded_blank = torch.stack([((output['token_valid'] & ~eligible)[labels == d]).sum()
                                   for d in range(count)]).float()
    excluded_pad = torch.stack([((~output['token_valid'])[labels == d]).sum()
                                 for d in range(count)]).float()
    return loss, dict(heads=all_stats, included=included.detach(),
                      excluded_blank=excluded_blank.detach(), excluded_pad=excluded_pad.detach(),
                      coefficient=grl_coefficient(config, progress)
                      if 'adversarial' in all_stats else None)
