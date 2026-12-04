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
    """Head minimizes CE; GRL reverses feature gradients exactly once.

    Blank windows (background confidence >= .95) and batch PAD are excluded.
    Confidence is computed from real pixels in dataset.prepare_image. No hard
    window-to-character assignments are made.
    """
    valid = output['token_valid'] & (output['space_confidence'] < .95)
    labels = torch.as_tensor(domain_ids, device=valid.device, dtype=torch.long)
    if labels.shape != (valid.shape[0],):
        raise ValueError('One domain ID is required for each image line')
    if labels.max() >= len(config.font_domain_names.split(',')):
        raise ValueError('Domain ID outside training vocabulary')
    valid = valid & (labels[:, None] >= 0)
    count = int(valid.sum().item())
    total_count = torch.tensor(float(count), device=valid.device)
    if distributed:
        dist.all_reduce(total_count)
    coefficient = grl_coefficient(config, progress)
    per_head = []
    correct = torch.zeros(len(config.font_domain_names.split(',')), device=valid.device)
    totals = torch.zeros_like(correct)
    for source in feature_sources(config):
        full_logits = output['font_logits'][source]
        if count:
            targets = labels[:, None].expand_as(valid)[valid]
            logits = full_logits[valid].float()
            per_head.append(F.cross_entropy(logits, targets))
            totals += torch.bincount(targets, minlength=len(totals)).float()
            correct += torch.bincount(targets[logits.argmax(-1) == targets], minlength=len(totals)).float()
        else:
            per_head.append(full_logits.sum() * 0)
    local_loss = torch.stack(per_head).mean()
    scale = (count * dist.get_world_size() / total_count.clamp_min(1)
             if distributed else 1.)
    return config.font_loss_weight * local_loss * scale, dict(
        loss_sum=float(local_loss.detach()) * count, count=count,
        correct=correct.detach(), totals=totals.detach(), coefficient=coefficient)
