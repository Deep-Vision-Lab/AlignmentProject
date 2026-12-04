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
    return ('local', 'fused') if config.font_feature_source == 'local_fused' else (config.font_feature_source,)


def font_adversarial_loss(output, domain_ids, config, progress, *, distributed=False):
    """Average valid ink windows per line, then lines per present domain.

    Global domain line counts make DDP gradients identical to a single
    process over the combined batch; missing domains and empty lines do
    not contribute. The gradient reversal is applied only in the model.
    """
    available = output['token_valid']
    confidence = output['space_confidence']
    if confidence is None or confidence.shape != available.shape:
        raise ValueError('Font supervision requires real window background confidence')
    valid = available & (confidence < config.font_blank_confidence)
    labels = torch.as_tensor(domain_ids, device=valid.device, dtype=torch.long)
    if labels.shape != (valid.shape[0],):
        raise ValueError('One domain ID is required for each image line')
    domains = len(config.font_domain_names.split(','))
    if ((labels >= domains) | (labels < -1)).any():
        raise ValueError('Domain ID outside training vocabulary')
    valid = valid & (labels[:, None] >= 0)
    line_counts = valid.sum(dim=1)
    ink_lines = line_counts > 0
    targets = labels[:, None].expand_as(valid)[valid]
    per_domain_lines = torch.zeros(domains, device=valid.device)
    per_domain_lines.scatter_add_(0, labels[ink_lines], torch.ones_like(labels[ink_lines], dtype=torch.float32))
    global_lines = per_domain_lines.clone()
    if distributed:
        dist.all_reduce(global_lines)
    present = (global_lines > 0).sum().clamp_min(1)
    correct = torch.zeros_like(per_domain_lines)
    totals = torch.zeros_like(per_domain_lines)
    per_head = []
    for source in feature_sources(config):
        full_logits = output['font_logits'][source]
        # Connect each head even on ranks without ink to keep DDP synchronized.
        domain_sums = full_logits.float().sum() * 0 + torch.zeros_like(per_domain_lines)
        if targets.numel():
            logits = full_logits[valid].float()
            ce = F.cross_entropy(logits, targets, reduction='none')
            line_sums = torch.zeros_like(line_counts, dtype=ce.dtype)
            line_sums.scatter_add_(0, valid.nonzero(as_tuple=True)[0], ce)
            domain_sums = domain_sums.scatter_add(0, labels[ink_lines],
                                                  line_sums[ink_lines] / line_counts[ink_lines])
            totals += torch.bincount(targets, minlength=domains).float()
            correct += torch.bincount(targets[logits.argmax(-1) == targets], minlength=domains).float()
        per_head.append(domain_sums)
    domain_loss_sums = torch.stack(per_head).mean(dim=0)
    local_loss = (domain_loss_sums / global_lines.clamp_min(1)).sum() / present
    scale = dist.get_world_size() if distributed else 1
    return config.font_loss_weight * local_loss * scale, dict(
        loss_sum=float(domain_loss_sums.detach().sum()), count=int(valid.sum().item()),
        domain_loss_sums=domain_loss_sums.detach(), domain_line_counts=per_domain_lines,
        correct=correct.detach(), totals=totals.detach(), coefficient=grl_coefficient(config, progress))
