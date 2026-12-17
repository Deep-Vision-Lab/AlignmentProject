"""Standalone training: data -> model -> objective -> train/validate -> checkpoint."""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields, replace
from functools import partial
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from tqdm.auto import tqdm

from dataloader import create_dataloaders, collate_samples, BalancedDomainSampler
from font_adversarial import font_adversarial_loss, disentangled_font_loss, grl_coefficient
from cnn_encoder import simple_cnn_channels
from losses import compute_loss, resolved_negative_targets
from model import AlignmentModel, validate_fusion_config
from parameters import Config, validate_objective, negatives_enabled, resolve_preprocessing_mode
from text_embedding import build_text_embedding
from text_embedding import ARABIC_LETTERS, clean_letters, fit_letter_prior


def build_model(config, initialize=True):
    return AlignmentModel(cnn_type=config.cnn_type, transformer_type=config.transformer_type,
                          embedding_dim=config.embedding_dim, window_width=config.window_width,
                          stride=config.window_stride, pretrained_cnn=initialize and config.cnn_pretrained,
                          use_positional_encoding=config.use_positional_encoding,
                          transformer_layers=config.transformer_layers,
                          transformer_heads=config.transformer_heads,
                          input_channels=1 if config.grayscale else 3, local_dropout=config.local_dropout,
                          transformer_dropout=config.transformer_dropout, rtl=config.rtl,
                          fusion_mode=config.fusion_mode,
                          use_gated_fusion=config.use_gated_fusion,
                          cnn_layers=config.cnn_layers,
                          variable_length_windows=config.variable_length_windows,
                          font_adversarial=config.font_adversarial,
                          font_domain_count=len(config.font_domain_names.split(',')) if (
                              config.font_adversarial or config.disentangled_font_mode != 'disabled') else 0,
                          font_feature_source=config.font_feature_source,
                          font_classifier_hidden_dim=config.font_classifier_hidden_dim,
                          attention_mode=config.attention_mode,
                          attention_radius=config.attention_radius,
                          positional_encoding=config.positional_encoding,
                          relative_bias_max_distance=config.relative_bias_max_distance,
                          learnable_residual_gates=config.learnable_residual_gates,
                          residual_gate_init=config.residual_gate_init,
                          alignment_embedding=config.alignment_embedding,
                          character_projection_dim=config.character_projection_dim,
                          character_subspace_mode=config.character_subspace_mode,
                          character_inventory=config.alphabet_inventory,
                          font_projection_dim=config.font_projection_dim,
                          disentangled_font_mode=config.disentangled_font_mode,
                          normal_font_level=config.normal_font_level,
                          adversarial_font_level=config.adversarial_font_level,
                          adversarial_font_pooling=config.adversarial_font_pooling,
                          adversarial_gru_hidden_dim=config.adversarial_gru_hidden_dim,
                          adversarial_gru_layers=config.adversarial_gru_layers,
                          font_blank_confidence=config.font_blank_confidence,
                          font_min_ink_pixels=config.font_min_ink_pixels,
                          font_pooling=config.font_pooling)


def resolve_device(device='auto', local_rank=0):
    if device == 'auto':
        if torch.cuda.is_available():
            return torch.device(f'cuda:{local_rank}')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(device)


def gradient_stats(model):
    """Return compact gradient diagnostics and fail on the first bad gradient."""
    model = model.module if isinstance(model, DistributedDataParallel) else model
    total_sq = 0.0
    maximum = 0.0
    absolute_sum = 0.0
    value_count = 0
    grad_params = grad_none = zero_grad = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            grad_none += 1
            continue
        grad = parameter.grad.detach().float()
        if not torch.isfinite(grad).all():
            raise FloatingPointError(f'Non-finite gradient detected: {name}')
        grad_params += 1
        norm = grad.norm(2).item()
        total_sq += norm * norm
        maximum = max(maximum, grad.abs().max().item())
        absolute_sum += grad.abs().sum().item()
        value_count += grad.numel()
        if norm == 0.:
            zero_grad += 1

    def block_norm(prefixes):
        total = 0.
        found = False
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and any(name == prefix or name.startswith(prefix + '.') for prefix in prefixes):
                value = parameter.grad.detach().float().norm(2).item()
                total += value * value
                found = True
        return total ** .5 if found else None

    return dict(global_norm=total_sq ** .5, grad_max=maximum,
                grad_mean=absolute_sum / value_count if value_count else 0.,
                grad_params=grad_params, grad_none=grad_none, grad_zero=zero_grad,
                grad_nonfinite=0, cnn=block_norm(('cnn',)),
                transformer=block_norm(('transformer',)), local_projection=block_norm(('cnn.projection',)),
                fusion=block_norm(('fusion', 'fusion_norm')),
                font=block_norm(('font_classifiers','normal_font_classifier','adversarial_font_classifier')),
                character_projection=block_norm(('character_projection',)),
                font_projection=block_norm(('font_projection',)),
                normal_font_head=block_norm(('normal_font_classifier',)),
                adversarial_font_head=block_norm(('adversarial_font_classifier',)),
                residual_gate_grads={name: float(parameter.grad.detach().float().norm())
                                     if parameter.grad is not None else None
                                     for name, parameter in model.transformer.named_parameters()
                                     if name.startswith(('attention_gates.', 'ffn_gates.'))})


def _format_value(value):
    return 'n/a' if value is None else f'{value:.4f}'


def _batch_postfix(stats, optimizer=None, gradients=None, device=None):
    values = dict(loss=_format_value(stats['total']), pos=_format_value(stats['positive_cost']),
                  sigreg=_format_value(stats['sigreg']),
                  evaluated=stats['evaluated'], skipped=stats['skipped'],
                  windows=_format_value(stats.get('mean_windows')), letters=_format_value(stats.get('mean_letters')))
    if stats.get('space_tokens'):
        values['spaceSkip'] = f'{100 * stats["space_skipped_expected"] / stats["space_tokens"]:.0f}%'
    if stats.get('alignment_loss') == 'soft_drop_dtw' and stats['evaluated']:
        values['inkCov'] = f'{100*stats["text_coverage_sum"]/stats["evaluated"]:.0f}%'
        values['drop'] = f'{stats["dropped_real"]/stats["evaluated"]:.1f}'
    if stats.get('font_count'):
        values['font'] = _format_value(stats.get('font_macro_loss'))
        values['grl'] = f'{stats["grl_coefficient"]:.2f}'
    if stats.get('normal_font_loss') is not None:
        values['nFont'] = _format_value(stats['normal_font_loss'])
    if stats.get('adversarial_font_loss') is not None:
        values['aFont'] = _format_value(stats['adversarial_font_loss'])
        values['grl'] = f'{stats["grl_coefficient"]:.2f}'
    if stats.get('local_positive_dtw') is not None:
        values['local'] = _format_value(stats['local_positive_dtw'])
    if stats.get('negative_loss_type') == 'hybrid_typed':
        values.update(sNeg=_format_value(stats['strong_cost_sum'] / stats['strong_count'] if stats['strong_count'] else None),
                      sLoss=_format_value(stats['strong_sum'] / stats['strong_count'] if stats['strong_count'] else None),
                      wrongP=_format_value(stats['wrong_probability_sum'] / stats['wrong_count'] if stats['wrong_count'] else None),
                      wrongL=_format_value(stats['typed_wrong_sum'] / stats['wrong_count'] if stats['wrong_count'] else None),
                      ordNeg=_format_value(stats['order_cost_sum'] / stats['order_count'] if stats['order_count'] else None),
                      ordL=_format_value(stats['order_sum'] / stats['order_count'] if stats['order_count'] else None))
    elif stats.get('negative_training_enabled', stats.get('ranking_candidates', 0) > 0):
        count = stats['ranking_candidates']
        values.update(negCost=_format_value(stats['negative_cost_sum'] / count if count else None),
                      hardNeg=_format_value(stats['hard_cost_sum'] / stats['hard_count'] if stats['hard_count'] else None),
                      target=_format_value(stats['target_sum'] / count if count else None),
                      absNeg=_format_value(stats['absolute_negative_loss']),
                      rank=_format_value(stats.get('ranking_loss')),
                      targetOK=f'{100 * stats["hard_target_success"] / stats["hard_count"]:.0f}%'
                      if stats['hard_count'] else 'n/a')
    elif stats.get('negative_warmup'):
        values['negatives'] = 'warmup'
    if optimizer is not None:
        values['lr'] = f'{optimizer.param_groups[0]["lr"]:.2e}'
    if gradients:
        values.update(g=f'{gradients["global_norm"]:.3f}', cnn=_format_value(gradients['cnn']),
                      tr=_format_value(gradients['transformer']), fus=_format_value(gradients['fusion']))
    if device is not None and device.type == 'cuda':
        values['mem'] = f'{torch.cuda.memory_allocated(device) / 1024 ** 3:.1f}G'
    return values


def build_loaders(dataset, config, split_ids=None, books=None):
    extra_roots = tuple(path.strip() for path in config.additional_datasets.split(',') if path.strip())
    if extra_roots and books is not None:
        raise ValueError('Combined datasets auto-discover books; do not pass --books')
    if books is None and split_ids is not None and not extra_roots:
        ids = [sid for values in split_ids.values() for sid in values]
        prefixes = {sid.split(':', 1)[0] for sid in ids}
        if prefixes and all(prefix in {'BookA', 'BookB', 'BookC'} or
                            re.fullmatch(r'P[0-9]+', prefix) for prefix in prefixes):
            books = sorted(prefix[4:] if prefix.startswith('Book') else prefix
                           for prefix in prefixes)
    roots = (dataset, *extra_roots) if extra_roots else dataset
    loaders = create_dataloaders(roots, config.dataset_type, config.train_ratio, config.val_ratio,
                              config.test_ratio, config.split_mode, config.split_seed,
                              config.batch_size, config.num_workers, config.augmentation,
                              split_ids=split_ids, paired=config.paired, books=books,
                              balance_books=config.balance_books,
                              image_size=(config.image_height,config.image_width),
                              grayscale=config.grayscale, crop=config.crop, binarize=config.binarize,
                              preserve_aspect_ratio=config.preserve_aspect_ratio,
                              original_image_size=config.original_image_size,
                              window_width=config.window_width if config.alignment_loss == 'soft_drop_dtw' or config.variable_length_windows or config.font_adversarial else None,
                              window_stride=config.window_stride if config.alignment_loss == 'soft_drop_dtw' or config.variable_length_windows or config.font_adversarial else None,
                              space_foreground_threshold=config.space_foreground_threshold)
    for loader in loaders[:2]:
        loader.dataset.negative_config = config if negatives_enabled(config) else None
    return loaders


def _training_domains(dataset):
    names = {side.get('domain_id') or record.get('book_id')
             for record in dataset.records for side in record['sides']}
    if None in names:
        raise ValueError('Adversarial training needs explicit font/manuscript metadata or a named book')
    return sorted(names)


def _validation_mask_scores(batch, output, records, config, *, return_domains=False):
    """Existing image-only route and source-coordinate masks, GT used only afterward."""
    from evaluate import match_features, region_mask, score_mask
    from PIL import Image
    rows = []
    size = len(batch['sample_id'])
    for index, sample_id in enumerate(batch['sample_id']):
        record = records[sample_id]
        if len(record['sides']) != 2 or any(not side.get('mask') for side in record['sides']):
            continue
        # Positive foreground metrics exclude empty-mask negative pairs.
        masks_have_foreground = []
        for side in record['sides']:
            with Image.open(side['mask']) as image:
                masks_have_foreground.append(bool((np.asarray(image.convert('L')) >= 128).any()))
        if not all(masks_have_foreground):
            continue
        sides = (index, size + index)
        features = [output[config.alignment_embedding][i][output['token_valid'][i]] for i in sides]
        physical = [output['physical_window_indices'][i][output['token_valid'][i]].cpu().numpy()
                    for i in sides]
        match = match_features(features[0], features[1], physical[0], physical[1])
        scores = [score_mask(region_mask(match['regions'], side, batch['geometry'][index][side],
                                          config.window_width, config.window_stride),
                             record['sides'][side]['mask']) for side in (0, 1)]
        if all(row['status'] == 'available' for row in scores):
            metrics = [sum(row[key] for row in scores) / 2
                       for key in ('iou', 'f1', 'precision', 'recall')]
            rows.append((metrics, tuple(batch['domain_names'][index])) if return_domains else metrics)
    return rows


def _batch_lines(batch, device):
    images, texts = batch['image'], list(batch['text'])
    windows = batch.get('windows')
    confidence = [sides[0] for sides in batch['space_confidence']]
    if batch['image2'] is not None and (torch.is_tensor(batch['image2']) or
                                       isinstance(batch['image2'], list) and any(torch.is_tensor(x) for x in batch['image2'])):
        images = torch.cat((images,batch['image2'])) if torch.is_tensor(images) else images + batch['image2']
        if isinstance(windows,list): windows = windows + batch['windows2']
        texts.extend(batch['text2'])
        confidence.extend(sides[1] for sides in batch['space_confidence'])
    return (images.to(device) if torch.is_tensor(images) else [x.to(device) for x in images]), texts, confidence, (
        [x.to(device) for x in windows] if isinstance(windows,list) and all(torch.is_tensor(x) for x in windows) else None)


def _embedding_diagnostics(output, texts, text_encoder, config=None):
    """Detached cosine and representation diagnostics for a batch."""
    values = {key: [] for key in ('positive_similarity', 'negative_similarity',
              'similarity_min', 'similarity_max', 'similarity_mean', 'similarity_std',
              'local_vector_norm', 'contextual_vector_norm', 'fused_vector_norm')}
    with torch.no_grad():
        for index, raw_text in enumerate(texts):
            letters = clean_letters(raw_text)
            valid = output['token_valid'][index]
            if not letters or not valid.any():
                continue
            selected = getattr(config, 'alignment_embedding', 'fused')
            visual = output[selected][index][valid].detach().float()
            own = text_encoder.encode(''.join(letters)).detach().float()
            matrix = visual @ own.T
            values['positive_similarity'].append(float(matrix.max(dim=0).values.mean()))
            values['similarity_min'].append(float(matrix.min()))
            values['similarity_max'].append(float(matrix.max()))
            values['similarity_mean'].append(float(matrix.mean()))
            values['similarity_std'].append(float(matrix.std(unbiased=False)))
            absent = ''.join(letter for letter in ARABIC_LETTERS if letter not in set(letters))
            if absent:
                other = text_encoder.encode(absent).detach().float()
                values['negative_similarity'].append(float((visual @ other.T).max(dim=1).values.mean()))
            for key, tensor_key in (('local_vector_norm', 'local'),
                                    ('contextual_vector_norm', 'context'),
                                    ('fused_vector_norm', 'fused')):
                if output.get(tensor_key) is not None:
                    values[key].append(float(output[tensor_key][index][valid].detach().float().norm(dim=-1).mean()))
        gate = output.get('fusion_gate')
        gate_stats = None
        if gate is not None:
            gate = gate[output['token_valid']].detach().float()
            gate_stats = dict(mean=float(gate.mean()), std=float(gate.std(unbiased=False)),
                              min=float(gate.min()), max=float(gate.max()))
    return values, gate_stats


def _run_epoch(model, text_encoder, loader, config, device, optimizer=None, max_batches=0,
               epoch=None, epochs=None, rank=0):
    training = optimizer is not None
    if hasattr(loader.dataset, 'set_epoch'):
        loader.dataset.set_epoch((epoch or 1) if training else 0)
    warmup = training and (epoch or 1) <= config.negative_warmup_epochs
    active_config = (replace(config, negative_dtw_weight=0., strong_negative_weight=0.,
                             wrong_letter_weight=0., order_negative_weight=0.) if warmup else config)
    model.train(training)
    text_encoder.eval()
    distributed = training and dist.is_available() and dist.is_initialized()
    # DTW is aggregated per LINE, including both sides, excluding empty text.
    # SIGReg is a token-weighted batch-population statistic, not a per-line loss.
    totals = torch.zeros(27,dtype=torch.float32 if device.type == 'mps' else torch.float64,
                         device=device)
    typed_totals = torch.zeros(20, dtype=totals.dtype, device=device)
    drop_totals = torch.zeros(3, dtype=totals.dtype, device=device)
    domain_count = len(config.font_domain_names.split(',')) if (
        config.font_adversarial or config.disentangled_font_mode != 'disabled') else 0
    font_totals = torch.zeros(6 * domain_count, dtype=totals.dtype, device=device)
    disentangled_totals = torch.zeros(11 * domain_count, dtype=totals.dtype, device=device)
    local_totals = torch.zeros(2, dtype=totals.dtype, device=device)
    mask_totals = torch.zeros(5, dtype=totals.dtype, device=device)
    cross_mask_totals = torch.zeros(2, dtype=totals.dtype, device=device)
    mask_records = ({r['sample_id']: r for r in loader.dataset.records}
                    if not training and any(len(r['sides']) == 2 and
                                            all(s.get('mask') for s in r['sides'])
                                            for r in loader.dataset.records) else {})
    last_grl = 0.
    corruption, skip_reasons = Counter(), Counter()
    negative_cost_min, negative_cost_max = float('inf'), float('-inf')
    positive_cost_min, positive_cost_max = float('inf'), float('-inf')
    hard_cost_min, hard_cost_max = float('inf'), float('-inf')
    strong_cost_min = float('inf')
    target_min_seen, target_max_seen = float('inf'), float('-inf')
    started = time.monotonic()
    gradient_batches = []
    diagnostics = []
    gates = []
    residual_batches = []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    batch_total = min(len(loader), max_batches) if max_batches else len(loader)
    phase = 'TRAIN' if training else 'VAL'
    progress = tqdm(loader, desc=f'Epoch {epoch}/{epochs} {phase}' if epoch else phase,
                    total=batch_total, dynamic_ncols=True, leave=True, disable=rank != 0)
    for index,batch in enumerate(progress):
        if max_batches and index >= max_batches:
            break
        images,texts,confidence,windows = _batch_lines(batch,device)
        negative_texts = negative_metadata = None
        if negatives_enabled(active_config):
            nested = batch.get('negative_texts')
            if nested is None:
                raise ValueError('Negative training requires a dataset view configured by build_loaders')
            negative_texts = [sides[0] for sides in nested]
            meta_nested = batch.get('negative_metadata')
            negative_metadata = [sides[0] for sides in meta_nested] if meta_nested is not None else None
            if len(texts) > len(batch['text']):
                negative_texts += [sides[1] for sides in nested]
                if negative_metadata is not None:
                    negative_metadata += [sides[1] for sides in meta_nested]
        for sides in batch.get('negative_stats', []):
            for info in sides:
                corruption.update({k: info.get(k, 0) for k in ('requested','generated','shortfall','attempts')})
                corruption.update({'rejected_'+k: v for k,v in info['rejections'].items()})
                corruption.update({'operation_'+k: v for k,v in info['operations'].items()})
                for kind, row in info.get('by_type', {}).items():
                    for key in ('requested', 'generated', 'shortfall'):
                        corruption[f'{kind}_{key}'] += row[key]
        for sides in batch.get('negative_metadata', []):
            for entries in sides:
                corruption['corruption_ratio_sum'] += sum(item['corruption_ratio'] for item in entries)
                corruption['corruption_ratio_count'] += len(entries)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            progress_fraction = ((max(0, (epoch or 1) - 1) + index / max(1, len(loader))) /
                                 max(1, epochs or config.epochs))
            grl = (grl_coefficient(config, progress_fraction) if (
                config.font_adversarial or config.disentangled_font_mode in {'adversarial', 'both'}) else None)
            ink_rows = ([sides[0] for sides in batch['font_ink_pixels']] +
                        ([sides[1] for sides in batch['font_ink_pixels']]
                         if len(texts) > len(batch['text']) else [])) if 'font_ink_pixels' in batch else None
            amp_context = (torch.autocast(device_type='cuda', dtype=torch.bfloat16,
                                          enabled=config.use_amp)
                           if device.type == 'cuda' else nullcontext())
            with amp_context:
                output = model(images, space_confidence=confidence if all(row is not None for row in confidence) else None,
                               window_tensors=windows, font_grl_coefficient=grl,
                               font_ink_pixels=ink_rows)
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            residual_batches.append(raw_model.transformer.last_residual_norms)
            loss,stats = compute_loss(output,texts,text_encoder,active_config, negative_texts=negative_texts,
                                     negative_metadata=negative_metadata,
                                     distributed_statistics=distributed,
                                     sketch_seed=None if training else config.seed)
            font_stats = None
            disentangled_stats = None
            if config.font_adversarial:
                vocabulary = config.font_domain_names.split(',')
                names = [sides[0] for sides in batch['domain_names']]
                if len(texts) > len(batch['text']):
                    names.extend(sides[1] for sides in batch['domain_names'])
                ids = [vocabulary.index(name) if name in vocabulary else -1 for name in names]
                if training and any(value < 0 for value in ids):
                    raise ValueError('Training line has domain absent from saved training vocabulary')
                font_loss, font_stats = font_adversarial_loss(
                    output, ids, config, progress_fraction, distributed=distributed,
                    ink_pixels=ink_rows)
                if training:
                    loss = loss + font_loss
                    stats['total'] += float(font_loss.detach())
                last_grl = font_stats['coefficient']
                font_totals += torch.cat(tuple(font_stats[key].to(font_totals.dtype) for key in (
                    'line_loss_sums', 'line_counts', 'included', 'excluded_blank',
                    'excluded_pad', 'correct')))
            if config.disentangled_font_mode != 'disabled':
                vocabulary = config.font_domain_names.split(',')
                names = [sides[0] for sides in batch['domain_names']]
                if len(texts) > len(batch['text']):
                    names.extend(sides[1] for sides in batch['domain_names'])
                ids = [vocabulary.index(name) if name in vocabulary else -1 for name in names]
                if training and any(value < 0 for value in ids):
                    raise ValueError('Training line has domain absent from saved training vocabulary')
                disentangled_loss, disentangled_stats = disentangled_font_loss(
                    output, ids, config, progress_fraction, distributed=distributed)
                if training:
                    loss = loss + disentangled_loss
                    stats['total'] += float(disentangled_loss.detach())
                last_grl = disentangled_stats['coefficient']
                zeros = disentangled_totals.new_zeros(domain_count)
                rows = []
                for head in ('normal', 'adversarial'):
                    head_stats = disentangled_stats['heads'].get(head)
                    rows.extend(head_stats[key].to(disentangled_totals.dtype) if head_stats else zeros
                                for key in ('loss_sums', 'line_counts', 'correct', 'totals'))
                rows.extend(disentangled_stats[key].to(disentangled_totals.dtype)
                            for key in ('included', 'excluded_blank', 'excluded_pad'))
                disentangled_totals += torch.cat(rows)
            if mask_records:
                for row, domains in _validation_mask_scores(batch, output, mask_records, config,
                                                              return_domains=True):
                    mask_totals += mask_totals.new_tensor([*row, 1])
                    if domains[0] != domains[1]:
                        cross_mask_totals += cross_mask_totals.new_tensor([row[1], 1])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite objective; no optimizer step taken')
            if training and not stats['global_evaluated']:
                raise ValueError(f'No feasible positive transcripts in the global batch; no step taken: {stats["skip_reasons"]}')
            if training and negatives_enabled(active_config) and not stats['global_ranking_candidates'] and config.negative_loss_type != 'hybrid_typed':
                raise ValueError('Negative training is enabled, but this batch produced no valid negative alignments; no step taken')
            if training:
                loss.backward()
                gradients = gradient_stats(model)
                gradient_batches.append(gradients)
                if gradients['global_norm'] == 0. and rank == 0:
                    tqdm.write(f'WARNING: global gradient norm is zero at epoch {epoch} batch {index + 1}')
                optimizer.step()
            else:
                gradients = None
            batch_diagnostics, gate_stats = _embedding_diagnostics(output, texts, text_encoder, config)
            diagnostics.append(batch_diagnostics)
            if gate_stats is not None:
                gates.append(gate_stats)
        tokens = stats['valid_tokens']
        skip_reasons.update(stats['skip_reasons'])
        skip_reasons.update({'negative_'+k: v for k,v in stats['negative_skip_reasons'].items()})
        if stats['skipped'] and rank == 0:
            tqdm.write(f'Skipped {stats["skipped"]} lines: {stats["skip_reasons"]}')
        evaluated = stats['evaluated']
        batch_stats = dict(stats, mean_windows=(sum(t for t, _ in stats['lengths']) / evaluated
                                                 if evaluated else None),
                           mean_letters=(sum(l for _, l in stats['lengths']) / evaluated
                                         if evaluated else None),
                           negative_training_enabled=negatives_enabled(active_config),
                           negative_warmup=bool(negatives_enabled(config) and not negatives_enabled(active_config)),
                           negative_loss_type=config.negative_loss_type)
        batch_stats['alignment_loss'] = config.alignment_loss
        if font_stats is not None:
            positive_lines = font_stats['line_counts'] > 0
            macro = (float((font_stats['line_loss_sums'][positive_lines] /
                            font_stats['line_counts'][positive_lines]).mean())
                     if positive_lines.any() else None)
            batch_stats.update(font_macro_loss=macro, font_count=font_stats['count'],
                               grl_coefficient=last_grl)
        if disentangled_stats is not None:
            for head, head_stats in disentangled_stats['heads'].items():
                mask = head_stats['line_counts'] > 0
                batch_stats[head+'_font_loss'] = float((head_stats['loss_sums'][mask] /
                                                        head_stats['line_counts'][mask]).mean()) if mask.any() else None
            batch_stats['grl_coefficient'] = last_grl
        progress.set_postfix(_batch_postfix(batch_stats, optimizer, gradients, device))
        if index == 0 and epoch in (None, 1) and rank == 0 and active_config.negative_dtw_weight and stats['ranking_candidates']:
            mean_target = stats['target_sum'] / stats['ranking_candidates']
            if stats['positive_cost'] is not None and stats['positive_cost'] > mean_target:
                tqdm.write(f'WARNING: initial mean positive cost {stats["positive_cost"]:.4f} '
                           f'exceeds mean negative rejection target {mean_target:.4f}')
            if stats['hard_count'] and stats['hard_target_success'] / stats['hard_count'] > .90:
                tqdm.write('WARNING: initial hard-negative target success exceeds 90%; '
                           'the rejection target may still be too easy')
        if (index == 0 and epoch in (None, 1) and rank == 0 and
                config.negative_loss_type == 'hybrid_typed' and stats['strong_count']):
            mean_target = stats['strong_target_sum'] / stats['strong_count']
            if stats['positive_cost'] is not None and stats['positive_cost'] > mean_target:
                tqdm.write(f'WARNING: initial mean positive cost {stats["positive_cost"]:.4f} '
                           f'exceeds mean strong-negative target {mean_target:.4f}')
            if stats['strong_target_success'] / stats['strong_count'] > .90:
                tqdm.write('WARNING: initial strong-negative target success exceeds 90%; '
                           'the rejection target may be too easy')
        if stats['negative_cost_min'] is not None:
            negative_cost_min = min(negative_cost_min, stats['negative_cost_min'])
            negative_cost_max = max(negative_cost_max, stats['negative_cost_max'])
        if stats['positive_cost_min'] is not None:
            positive_cost_min = min(positive_cost_min, stats['positive_cost_min'])
            positive_cost_max = max(positive_cost_max, stats['positive_cost_max'])
        if stats['hard_cost_min'] is not None:
            hard_cost_min = min(hard_cost_min, stats['hard_cost_min'])
            hard_cost_max = max(hard_cost_max, stats['hard_cost_max'])
        if stats['strong_cost_min'] is not None:
            strong_cost_min = min(strong_cost_min, stats['strong_cost_min'])
        if stats['target_min'] is not None:
            target_min_seen = min(target_min_seen, stats['target_min'])
            target_max_seen = max(target_max_seen, stats['target_max'])
        totals += totals.new_tensor([stats['dtw_sum'],stats['evaluated'],stats['skipped'],
                                      (stats['sigreg'] or 0.)*tokens,tokens,
                                      sum(t for t,l in stats['lengths']),
                                      sum(l for t,l in stats['lengths']),1,
                                      stats['objective_sum'], stats['ranked_lines'], stats['ranking_candidates'],
                                      stats['ranking_correct'], stats['ranking_margin_sum'],
                                      stats['negative_cost_sum'], stats['margin_violations'],
                                      stats['absolute_sum'], stats['ranking_sum'], stats['wrong_sum'],
                                      stats['hard_cost_sum'], stats['hard_count'], stats['target_sum'],
                                      stats['target_success'],
                                      stats['positive_below_reference'],
                                      stats['hard_target_success'], stats['hard_target_count'],
                                      stats['space_tokens'], stats['space_skipped_expected']])
        typed_totals += typed_totals.new_tensor([
            stats['strong_sum'], stats['strong_count'], stats['strong_cost_sum'],
            stats['strong_target_sum'], stats['strong_target_success'],
            stats['typed_wrong_sum'], stats['wrong_count'], stats['local_count'],
            stats['wrong_probability_sum'], stats['correct_probability_sum'],
            stats['changed_positions_count'], stats['order_sum'], stats['order_count'],
            stats['order_cost_sum'], stats['order_gap_sum'], stats['order_success'],
            stats['strong_slot_1_sum'], stats['strong_slot_1_count'],
            stats['strong_slot_2_sum'], stats['strong_slot_2_count']])
        drop_totals += drop_totals.new_tensor([stats['dropped_real'], stats['matched_cells'],
                                               stats['text_coverage_sum']])
        local_totals += local_totals.new_tensor([stats['local_positive_sum'],
                                                stats['local_positive_evaluated']])
    progress.close()
    if distributed:
        dist.all_reduce(totals)
        dist.all_reduce(typed_totals)
        dist.all_reduce(drop_totals)
        dist.all_reduce(local_totals)
        residual_per_rank = [None] * dist.get_world_size()
        dist.all_gather_object(residual_per_rank, (residual_batches,
            [row['residual_gate_grads'] for row in gradient_batches]))
        residual_batches = [entry for rows, _ in residual_per_rank for entry in rows]
        gate_gradient_batches = [entry for _, rows in residual_per_rank for entry in rows]
        if config.font_adversarial:
            dist.all_reduce(font_totals)
        if config.disentangled_font_mode != 'disabled':
            dist.all_reduce(disentangled_totals)
        details = [None] * dist.get_world_size()
        dist.all_gather_object(details, (dict(corruption), dict(skip_reasons),
                                         negative_cost_min, negative_cost_max,
                                         positive_cost_min, positive_cost_max,
                                         hard_cost_min, hard_cost_max, target_min_seen, target_max_seen,
                                         strong_cost_min))
        corruption, skip_reasons = Counter(), Counter()
        negative_cost_min, negative_cost_max = float('inf'), float('-inf')
        positive_cost_min, positive_cost_max = float('inf'), float('-inf')
        hard_cost_min, hard_cost_max = float('inf'), float('-inf')
        target_min_seen, target_max_seen = float('inf'), float('-inf')
        strong_cost_min = float('inf')
        for c, s, low, high, pos_low, pos_high, hard_low, hard_high, target_low, target_high, strong_low in details:
            corruption.update(c); skip_reasons.update(s)
            negative_cost_min = min(negative_cost_min, low)
            negative_cost_max = max(negative_cost_max, high)
            positive_cost_min = min(positive_cost_min, pos_low)
            positive_cost_max = max(positive_cost_max, pos_high)
            hard_cost_min = min(hard_cost_min, hard_low)
            hard_cost_max = max(hard_cost_max, hard_high)
            target_min_seen = min(target_min_seen, target_low)
            target_max_seen = max(target_max_seen, target_high)
            strong_cost_min = min(strong_cost_min, strong_low)
    else:
        gate_gradient_batches = [row['residual_gate_grads'] for row in gradient_batches]
    (dtw_sum,n,skipped,sig_sum,tokens,windows,letters,batches,neg_sum,ranked,
     candidates,correct,margins,negative_cost_sum,margin_violations,absolute_sum,
     ranking_sum,wrong_sum,hard_cost_sum,hard_count,target_sum,target_success,
     positive_below_reference,hard_target_success,hard_target_count,
     space_tokens,space_skipped_expected) = totals.tolist()
    (strong_sum,strong_count,strong_cost_sum,strong_target_sum,strong_target_success,
     typed_wrong_sum,wrong_count,local_count,wrong_probability_sum,correct_probability_sum,
     changed_positions_count,order_sum,order_count,order_cost_sum,order_gap_sum,
     order_success,strong_slot_1_sum,strong_slot_1_count,strong_slot_2_sum,
     strong_slot_2_count) = typed_totals.tolist()
    dropped_real, matched_cells, text_coverage_sum = drop_totals.tolist()
    positive = dtw_sum/n if n else None
    sigreg = sig_sum/tokens if tokens and config.sigreg_weight else None
    negative = neg_sum/ranked if ranked else None
    local_positive = local_totals[0].item() / local_totals[1].item() if local_totals[1] else None
    total = None if positive is None else (config.positive_dtw_weight*positive +
                                           config.local_positive_dtw_weight*(local_positive or 0.) +
                                           config.sigreg_weight*(sigreg or 0.)
                                           + active_config.negative_dtw_weight*(negative or 0.)
                                           + active_config.ranking_aux_weight*(ranking_sum/ranked if ranked else 0.)
                                           + active_config.wrong_letter_unlikelihood_weight*(wrong_sum/ranked if ranked else 0.)
                                           + active_config.strong_negative_weight*(strong_sum/strong_count if strong_count else 0.)
                                           + active_config.wrong_letter_weight*(typed_wrong_sum/wrong_count if wrong_count else 0.)
                                           + active_config.order_negative_weight*(order_sum/order_count if order_count else 0.))
    result = dict(total=total,total_loss=total,positive_dtw=positive,positive_cost=positive,
                local_positive_dtw=local_positive,
                weighted_local_positive=config.local_positive_dtw_weight*(local_positive or 0.),
                positive_cost_mean=positive,
                positive_cost_min=positive_cost_min if n else None,
                positive_cost_max=positive_cost_max if n else None,
                negative_objective=negative,sigreg=sigreg,
                negative_cost_mean=negative_cost_sum/candidates if candidates else None,
                negative_cost_min=negative_cost_min if candidates else None,
                negative_cost_max=negative_cost_max if candidates else None,
                hard_negative_cost_mean=hard_cost_sum/hard_count if hard_count else None,
                hard_negative_cost_min=hard_cost_min if hard_count else None,
                hard_negative_cost_max=hard_cost_max if hard_count else None,
                negative_target_mean=target_sum/candidates if candidates else None,
                negative_target_min=target_min_seen if candidates else None,
                negative_target_max=target_max_seen if candidates else None,
                negative_target_success_rate=target_success/candidates if candidates else None,
                hard_negative_target_success_rate=(hard_target_success/hard_target_count
                                                   if hard_target_count else None),
                fraction_negative_above_target=target_success/candidates if candidates else None,
                fraction_positive_below_reference=positive_below_reference/n if n else None,
                absolute_negative_loss=absolute_sum/ranked if ranked else None,
                ranking_loss=ranking_sum/ranked if ranked else None,
                wrong_letter_loss=wrong_sum/ranked if ranked else None,
                hard_negatives=int(margin_violations),
                ranking_margin_violations=int(margin_violations),
                hard_negative_count=int(hard_count),
                negative_training_enabled=negatives_enabled(active_config),
                negative_loss_type=config.negative_loss_type,
                dtw_normalization=config.dtw_normalization,
                negative_weight=active_config.negative_dtw_weight, ranked_lines=int(ranked),
                ranking_candidates=int(candidates), ranking_accuracy=correct/candidates if candidates else None,
                negative_gap_mean=margins/candidates if candidates else None,
                negative_minus_positive_mean=margins/candidates if candidates else None,
                negative_minus_positive_cost=margins/candidates if candidates else None,
                ranking_margin_loss=ranking_sum/ranked if ranked else None,
                corruption=dict(corruption),
                mean_corruption_ratio=(corruption['corruption_ratio_sum'] / corruption['corruption_ratio_count']
                                       if corruption['corruption_ratio_count'] else None),
                generator_severity=config.negative_severity,
                skip_reasons=dict(skip_reasons), alignment_objective=config.alignment_objective,
                weighted_sigreg=config.sigreg_weight*(sigreg or 0.),evaluated=int(n),skipped=int(skipped),
                valid_tokens=int(tokens),batches=int(batches),mean_windows=windows/n if n else None,
                mean_letters=letters/n if n else None,gamma=config.dtw_gamma,
                space_tokens=int(space_tokens), space_skipped_expected=space_skipped_expected,
                space_skip_fraction=(space_skipped_expected/space_tokens if space_tokens else None),
                alignment_loss=config.alignment_loss,
                dropped_real_windows_expected=dropped_real,
                dropped_real_fraction=(dropped_real/windows if windows else None),
                matched_cells_expected=matched_cells,
                matched_text_coverage=(text_coverage_sum/n if n else None),
                population='explicit-batch-subset' if max_batches else 'full-split',
                seconds=time.monotonic()-started)
    result.update(strong_neg_cost_mean=strong_cost_sum/strong_count if strong_count else None,
                  strong_neg_cost_min=strong_cost_min if strong_count else None,
                  strong_neg_1_cost_mean=strong_slot_1_sum/strong_slot_1_count if strong_slot_1_count else None,
                  strong_neg_2_cost_mean=strong_slot_2_sum/strong_slot_2_count if strong_slot_2_count else None,
                  strong_neg_target_mean=strong_target_sum/strong_count if strong_count else None,
                  strong_neg_target_margin_mean=(strong_cost_sum-strong_target_sum)/strong_count
                                                if strong_count else None,
                  positive_vs_strong_gap=(strong_cost_sum/strong_count-positive)
                                         if strong_count and positive is not None else None,
                  strong_neg_target_success=strong_target_success/strong_count if strong_count else None,
                  strong_neg_loss=strong_sum/strong_count if strong_count else None,
                  local_wrong_letter_loss=typed_wrong_sum/wrong_count if wrong_count else None,
                  wrong_letter_probability_mean=wrong_probability_sum/wrong_count if wrong_count else None,
                  correct_letter_probability_same_positions=correct_probability_sum/wrong_count if wrong_count else None,
                  changed_positions_count=int(changed_positions_count),
                  order_negative_cost=order_cost_sum/order_count if order_count else None,
                  positive_vs_order_gap=order_gap_sum/order_count if order_count else None,
                  order_loss=order_sum/order_count if order_count else None,
                  order_success_rate=order_success/order_count if order_count else None,
                  strong_negative_evaluated=int(strong_count), local_substitution_evaluated=int(local_count),
                  order_negative_evaluated=int(order_count))
    # Old machine-readable keys remain for ranking-mode consumers only. New
    # progress and summaries always use the unambiguous objective/cost names.
    if config.negative_loss_type == 'ranking':
        result.update(negative_dtw=negative, negative_dtw_mean=result['negative_cost_mean'],
                      negative_dtw_min=result['negative_cost_min'],
                      negative_dtw_max=result['negative_cost_max'], negative_margin_loss=result['ranking_loss'])
    for key in diagnostics[0] if diagnostics else ():
        values = [value for batch in diagnostics for value in batch[key]]
        result[key] = sum(values) / len(values) if values else None
    positive_similarity = result.get('positive_similarity')
    negative_similarity = result.get('negative_similarity')
    result['similarity_margin'] = (positive_similarity - negative_similarity
                                   if positive_similarity is not None and negative_similarity is not None else None)
    result['gate_mean'] = sum(item['mean'] for item in gates) / len(gates) if gates else None
    result['gate_std'] = sum(item['std'] for item in gates) / len(gates) if gates else None
    result['gate_min'] = min((item['min'] for item in gates), default=None)
    result['gate_max'] = max((item['max'] for item in gates), default=None)
    result['learning_rate'] = optimizer.param_groups[0]['lr'] if optimizer else config.learning_rate
    result['gpu_memory_mb'] = (torch.cuda.max_memory_allocated(device) / 1024 ** 2
                               if device.type == 'cuda' else None)
    if config.font_adversarial:
        (line_sums, line_counts, included, excluded_blank, excluded_pad,
         per_domain_correct) = font_totals.split(domain_count)
        recalls = per_domain_correct[included > 0] / included[included > 0]
        active = line_counts > 0
        font_loss = float((line_sums[active] / line_counts[active]).mean()) if active.any() else None
        result.update(font_loss=font_loss,
                      font_balanced_accuracy=float(recalls.mean()) if len(recalls) else None,
                      font_windows=int(included.sum()), grl_coefficient=last_grl,
                      font_domains=config.font_domain_names.split(','),
                      font_included_by_domain=dict(zip(config.font_domain_names.split(','),
                                                       map(int, included.tolist()))),
                      font_excluded_blank_by_domain=dict(zip(config.font_domain_names.split(','),
                                                              map(int, excluded_blank.tolist()))),
                      font_excluded_pad_by_domain=dict(zip(config.font_domain_names.split(','),
                                                            map(int, excluded_pad.tolist()))))
        if training and total is not None and font_loss is not None:
            result['total'] = result['total_loss'] = total + config.font_loss_weight * font_loss
    else:
        result.update(font_loss=None, font_balanced_accuracy=None, font_windows=0,
                      grl_coefficient=None)
    result['alignment_total'] = total
    result.update(normal_font_loss=None, adversarial_font_loss=None,
                  normal_font_balanced_accuracy=None, adversarial_font_balanced_accuracy=None)
    if config.disentangled_font_mode != 'disabled':
        chunks = disentangled_totals.split(domain_count)
        for offset, head in ((0, 'normal'), (4, 'adversarial')):
            sums, lines, correct, totals_head = chunks[offset:offset+4]
            active = lines > 0
            measured = totals_head > 0
            ce = float((sums[active] / lines[active]).mean()) if active.any() else None
            accuracy = float((correct[measured] / totals_head[measured]).mean()) if measured.any() else None
            if head in ('normal', 'adversarial') and head in (
                    ('normal', 'adversarial') if config.disentangled_font_mode == 'both' else
                    (config.disentangled_font_mode,)):
                result[head+'_font_loss'] = ce
                result[head+'_font_balanced_accuracy'] = accuracy
        names = config.font_domain_names.split(',')
        result.update(font_included_by_domain=dict(zip(names, map(int, chunks[8].tolist()))),
                      font_excluded_blank_by_domain=dict(zip(names, map(int, chunks[9].tolist()))),
                      font_excluded_pad_by_domain=dict(zip(names, map(int, chunks[10].tolist()))),
                      grl_coefficient=last_grl)
        if training and total is not None:
            result['total'] = result['total_loss'] = (total +
                config.normal_font_weight*(result['normal_font_loss'] or 0.) +
                config.adversarial_font_weight*(result['adversarial_font_loss'] or 0.))
    # Image-image mask metrics need paired validation masks; line-only datasets
    # have no such annotations and must not fabricate IoU/Dice values.
    result.update(alignment_iou=None, alignment_dice=None,
                  alignment_precision=None, alignment_recall=None)
    if mask_totals[-1] > 0:
        result.update(zip(('alignment_iou', 'alignment_dice', 'alignment_precision',
                           'alignment_recall'),
                          (mask_totals[:4] / mask_totals[-1]).tolist()))
    result['alignment_mask_pairs'] = int(mask_totals[-1].item())
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    transformer = raw_model.transformer
    result['residual_layers'] = []
    for index in range(len(transformer.layers)):
        def mean_residual(key):
            values = [row[index][key] for row in residual_batches]
            return sum(values) / len(values) if values else None
        def mean_gate_gradient(key):
            values = [row.get(f'{key}.{index}') for row in gate_gradient_batches]
            values = [value for value in values if value is not None]
            return sum(values) / len(values) if values else None
        result['residual_layers'].append(dict(
            layer=index + 1,
            alpha=float(transformer.attention_gates[index].detach()) if transformer.attention_gates is not None else 1.,
            beta=float(transformer.ffn_gates[index].detach()) if transformer.ffn_gates is not None else 1.,
            alpha_grad_norm=mean_gate_gradient('attention_gates'),
            beta_grad_norm=mean_gate_gradient('ffn_gates'),
            input_norm=mean_residual('input'), attention_update_norm=mean_residual('attention'),
            ffn_update_norm=mean_residual('ffn'), output_norm=mean_residual('output')))
    result['cross_font_dice'] = (float(cross_mask_totals[0] / cross_mask_totals[1])
                                 if cross_mask_totals[1] else None)
    result['cross_font_mask_pairs'] = int(cross_mask_totals[1].item())
    if training:
        def mean(name):
            values = [item[name] for item in gradient_batches if item[name] is not None]
            return sum(values) / len(values) if values else 0.
        result['gradients'] = dict(global_mean=mean('global_norm'),
                                   global_min=min((item['global_norm'] for item in gradient_batches), default=0.),
                                   global_max=max((item['global_norm'] for item in gradient_batches), default=0.),
                                   cnn_mean=mean('cnn'), transformer_mean=mean('transformer'),
                                   fusion_mean=mean('fusion'), font_mean=mean('font'),
                                   grad_max=mean('grad_max'),
                                   grad_mean=mean('grad_mean'), grad_params=mean('grad_params'),
                                   grad_none=mean('grad_none'), grad_zero=mean('grad_zero'),
                                   grad_nonfinite=mean('grad_nonfinite'))
        result['gradients'].update(character_projection_mean=mean('character_projection'),
            font_projection_mean=mean('font_projection'),
            normal_font_head_mean=mean('normal_font_head'),
            adversarial_font_head_mean=mean('adversarial_font_head'))
    return result


def train_one_epoch(model,text_encoder,loader,optimizer,config,device,max_batches=0,epoch=None,epochs=None,rank=0):
    return _run_epoch(model,text_encoder,loader,config,torch.device(device),optimizer,max_batches,epoch,epochs,rank)


def validate_one_epoch(model,text_encoder,loader,config,device,max_batches=0,epoch=None,epochs=None,rank=0):
    """Local unwrapped evaluation: no DDP collectives, updates or RNG side effects."""
    if isinstance(model,DistributedDataParallel):
        raise ValueError('Coordinated rank-zero validation requires model.module')
    if loader.dataset.augment:
        raise ValueError('Validation must use an augmentation-free dataset view')
    previous_evaluation_view = getattr(loader.dataset,'evaluation_view',False)
    if hasattr(loader.dataset,'evaluation_view'): loader.dataset.evaluation_view=True
    device = torch.device(device)
    modes = [(module,module.training) for module in list(model.modules())+list(text_encoder.modules())]
    python_rng,numpy_rng = random.getstate(),np.random.get_state()
    mps_rng = torch.mps.get_rng_state() if device.type == 'mps' else None
    loader_rng = loader.generator.get_state() if loader.generator is not None else None
    try:
        with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []), torch.no_grad():
            return _run_epoch(model,text_encoder,loader,config,device,max_batches=max_batches,
                              epoch=epoch,epochs=epochs,rank=rank)
    finally:
        if hasattr(loader.dataset,'evaluation_view'): loader.dataset.evaluation_view=previous_evaluation_view
        for module,mode in modes:
            module.training = mode
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        if mps_rng is not None:
            torch.mps.set_rng_state(mps_rng)
        if loader_rng is not None:
            loader.generator.set_state(loader_rng)


def save_checkpoint(path,model,optimizer,epoch,best_val,config,text_encoder,split_ids,**metadata):
    raw = model.module if isinstance(model,DistributedDataParallel) else model
    payload = dict(format_version=1,architecture_family='simple-alignment-core',
                   model=raw.state_dict(),text_embedding=text_encoder.state_dict(),
                   optimizer=optimizer.state_dict() if optimizer else None,epoch=epoch,best_val=best_val,
                   config=asdict(config),split_ids=split_ids,
                   split_manifest_sha256=hashlib.sha256(json.dumps(split_ids,sort_keys=True).encode()).hexdigest(),
                   parameter_count=sum(p.numel() for p in raw.parameters()),
                   letter_evidence_prior=getattr(text_encoder, 'letter_evidence_prior', None),
                   initialization=raw.cnn.initialization,
                   source_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                                text=True, check=False).stdout.strip(),
                   source_branch=subprocess.run(['git', 'branch', '--show-current'], capture_output=True,
                                                text=True, check=False).stdout.strip(),
                   source_status=subprocess.run(['git', 'status', '--short'], capture_output=True,
                                                text=True, check=False).stdout.strip(),
                   source_snapshot_sha256=os.environ.get('TRAIN_SOURCE_SHA256'), **metadata)
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(payload,temporary)
    temporary.replace(path)


def load_checkpoint(path,device='cpu', *, load_text=True):
    """Reconstruct format-1 checkpoints with strict model-state validation."""
    saved = torch.load(path,map_location='cpu',weights_only=False)  # trusted project checkpoints include RNG metadata
    if saved.get('format_version') != 1 or saved.get('architecture_family') != 'simple-alignment-core':
        raise ValueError('Incompatible legacy checkpoint: expected standalone simple-alignment-core format 1')
    # Phase 3/4 checkpoints saved this now-retired local auxiliary loss weight.
    # It affected training only; reconstruction uses the already-trained weights.
    # Preserve saved['config'] for provenance and reject other unknown fields.
    config_values = dict(saved['config'])
    config = Config(**config_values)
    model = build_model(config,initialize=False).to(device)
    state = dict(saved['model'])
    # Checkpoints saved before the concat projection was named: migrate the old
    # bare fusion Linear keys only when shapes match exactly (same tensors, new names).
    if 'fusion.weight' in state and 'fusion.concat_projection.weight' not in state:
        projection = model.fusion.concat_projection
        if projection is None or tuple(state['fusion.weight'].shape) != tuple(projection.weight.shape):
            raise ValueError('Checkpoint has legacy fusion.weight but no shape-matching concat projection')
        state['fusion.concat_projection.weight'] = state.pop('fusion.weight')
        state['fusion.concat_projection.bias'] = state.pop('fusion.bias')
    model.load_state_dict(state,strict=True)
    model.cnn.initialization = saved['initialization']
    # Image-only inference can skip constructing/restoring letter assets. The
    # default reconstruction used by training and loss evaluation is unchanged.
    text = None
    if load_text:
        text_dim = config.character_projection_dim if config.alignment_embedding == 'character' else config.embedding_dim
        text = build_text_embedding(config).to(device)
        text.load_state_dict(saved['text_embedding'],strict=True)
        text.letter_evidence_prior = saved.get('letter_evidence_prior')
    if hashlib.sha256(json.dumps(saved['split_ids'],sort_keys=True).encode()).hexdigest() != saved['split_manifest_sha256']:
        raise ValueError('Checkpoint split identity is inconsistent')
    model.eval()
    if text is not None:
        text.eval()
    return model,text,config,saved


def _print_dataset_summary(args, config, loaders, text_encoder):
    train_loader, val_loader, test_loader = loaders
    print('=' * 60, flush=True)
    print('DATASET', flush=True)
    print('=' * 60, flush=True)
    print(f'Paths: {train_loader.dataset.source_roots}', flush=True)
    print(f'Type: {train_loader.dataset.dataset_type}', flush=True)
    print(f'Total samples: {sum(len(loader.dataset) for loader in loaders)}', flush=True)
    for name, loader in (('Train', train_loader), ('Validation', val_loader), ('Test', test_loader)):
        print(f'{name}:', flush=True)
        print(f'  samples: {len(loader.dataset)}', flush=True)
        print(f'  batches: {len(loader)}', flush=True)
        if loader.dataset.source_layout in {'book_lines', 'book_flat', 'book_named', 'multi_book'}:
            by_book = Counter(record['book_id'] for record in loader.dataset.records)
            print(f'  books: {dict(sorted(by_book.items()))}', flush=True)
    if train_loader.dataset.source_layout == 'multi_book':
        print('Combined datasets: each source/book is split by page; source IDs remain distinct.', flush=True)
    elif train_loader.dataset.source_layout == 'book_flat':
        print('ArabicData2 CSV line splits overlap pages; using page-safe group splits.', flush=True)
    elif train_loader.dataset.source_layout == 'book_named':
        print('Named-book line images grouped by filename page for page-safe splits.', flush=True)
    print(f'Split mode: {config.split_mode}', flush=True)
    print(f'Split ratios: {config.train_ratio:.2f} / {config.val_ratio:.2f} / {config.test_ratio:.2f}', flush=True)
    if train_loader.dataset.source_layout in {'book_lines', 'book_flat', 'book_named', 'multi_book'}:
        print(f'Balance books: {"ON" if config.balance_books else "OFF (all lines retained)"}', flush=True)
    print('Augmentation:', flush=True)
    print(f'  train: {"ON" if train_loader.dataset.augment else "OFF"}', flush=True)
    print(f'  validation: {"ON" if val_loader.dataset.augment else "OFF"}', flush=True)
    print(f'  test: {"ON" if test_loader.dataset.augment else "OFF"}', flush=True)
    print(f'Image size: {"original cropped size" if config.original_image_size else f"{config.image_height}x{config.image_width}"}', flush=True)
    print(f'Preprocessing mode: {config.preprocessing_mode}', flush=True)
    print(f'Aspect-ratio preserving: {config.preserve_aspect_ratio}; variable windows: {config.variable_length_windows}', flush=True)
    print(f'Alignment loss: {config.alignment_loss}; PAD mandatory drop: {config.enable_padding_drop}', flush=True)
    if config.alignment_loss == 'soft_drop_dtw':
        print(f'Real SPACE/TEXT drop costs: {config.space_drop_cost} / {config.text_drop_cost}; '
              f'space detection: {config.space_detection_mode}, threshold={config.space_foreground_threshold}', flush=True)
        print(f'Minimum ink coverage: {config.min_positive_text_coverage} '
              f'(constraint {"ON" if config.enable_positive_coverage_constraint else "OFF"})', flush=True)
    print(f'Window width: {config.window_width}', flush=True)
    print(f'Window stride: {config.window_stride}', flush=True)
    print(f'CNN type: {config.cnn_type}', flush=True)
    if config.cnn_type == 'simple':
        print(f'CNN layers: {config.cnn_layers}', flush=True)
        print(f'CNN channels: {simple_cnn_channels(config.cnn_layers)}', flush=True)
    else:
        print(f'CNN layers: fixed {config.cnn_type} architecture', flush=True)
    print(f'CNN output dimension: {config.embedding_dim}', flush=True)
    print(f'Transformer: {config.transformer_type}', flush=True)
    print(f'Embedding dim: {config.embedding_dim}', flush=True)
    print(f'SIGReg: {"ENABLED (weight=" + str(config.sigreg_weight) + ")" if config.sigreg_weight else "DISABLED"}', flush=True)
    print(f'Positive DTW weight: {config.positive_dtw_weight}', flush=True)
    print(f'Negative DTW weight: {config.negative_dtw_weight}' +
          (' (legacy mode; unused by hybrid_typed)' if config.negative_loss_type == 'hybrid_typed' else ''), flush=True)
    print('Negative transcripts: ' + ('ENABLED' if negatives_enabled(config) else 'DISABLED'), flush=True)
    print(f'Negative count: {config.negative_count}', flush=True)
    if config.negative_loss_type != 'hybrid_typed':
        print(f'Negative margin: {config.negative_margin}', flush=True)
        print(f'Negative severity: {config.negative_severity}', flush=True)
        print(f'Negative operations: {config.negative_operations}', flush=True)
    print(f'Negative warmup epochs: {config.negative_warmup_epochs}', flush=True)
    print(f'Negative curriculum epochs: {config.negative_curriculum_epochs}', flush=True)
    print(f'Negative seed: {config.negative_seed}', flush=True)
    print(f'Negative loss type: {config.negative_loss_type}', flush=True)
    if config.negative_loss_type == 'hybrid_typed':
        print(f'Typed negatives: {config.strong_negative_count} strong + '
              f'{config.local_substitution_count} local substitution + '
              f'{config.order_negative_count} order', flush=True)
        print(f'Typed weights (strong/wrong/order): {config.strong_negative_weight} / '
              f'{config.wrong_letter_weight} / {config.order_negative_weight}', flush=True)
        print(f'Typed severities (strong/local): {config.strong_negative_severity} / '
              f'{config.local_substitution_severity}', flush=True)
        print(f'Order margin: {config.order_margin}', flush=True)
    if config.negative_loss_type != 'hybrid_typed':
        print(f'Hard negative k: {config.hard_negative_k}', flush=True)
    print(f'DTW normalization: {config.dtw_normalization}', flush=True)
    k, uniform_nll, target_min, target_max = resolved_negative_targets(config, text_encoder)
    print(f'Space mode: {config.space_mode}', flush=True)
    if config.space_mode == 'optional':
        print(f'Space skip penalty ratio: {config.space_skip_penalty_ratio}', flush=True)
        print('Space skip penalty: ' +
              (f'{config.space_skip_penalty_ratio * uniform_nll:.4f}' if uniform_nll is not None
               else 'per-line ratio × log(alphabet size)'), flush=True)
    print(f'Effective alphabet size: {k if k is not None else "variable per line (fixed-target legacy mode)"}', flush=True)
    print(f'Uniform-reference NLL: {uniform_nll if uniform_nll is not None else "variable per line"}', flush=True)
    print(f'Negative target mode: {config.negative_target_mode}', flush=True)
    print(f'Negative target min ratio: {config.negative_target_min_ratio}', flush=True)
    print(f'Negative target max ratio: {config.negative_target_max_ratio}', flush=True)
    print(f'Resolved target min: {target_min}', flush=True)
    print(f'Resolved target max: {target_max}', flush=True)
    print(f'Negative softness: {config.negative_softness}', flush=True)
    if config.negative_loss_type != 'hybrid_typed':
        print(f'Ranking auxiliary weight: {config.ranking_aux_weight}', flush=True)
        print(f'Wrong-letter unlikelihood weight: {config.wrong_letter_unlikelihood_weight}', flush=True)
    print(f'Alignment objective: {config.alignment_objective}; cost mode: {config.dtw_cost_mode}; '
          f'temperature: {config.competition_temperature}; gamma: {config.dtw_gamma}; '
          f'position prior: {config.position_prior}; vertical/horizontal: '
          f'{config.vertical_penalty}/{config.horizontal_penalty}', flush=True)
    print('=' * 60, flush=True)


def _print_runtime(device, world, rank, config):
    print('=' * 60, flush=True)
    print('RUNTIME', flush=True)
    print('=' * 60, flush=True)
    print(f'World size: {world}', flush=True)
    print(f'Rank: {rank}', flush=True)
    print(f'CUDA available: {torch.cuda.is_available()}', flush=True)
    print(f'Visible GPUs: {torch.cuda.device_count()}', flush=True)
    print(f'Device: {device}', flush=True)
    print(f'Fusion mode: {config.fusion_mode}', flush=True)
    print(f'Alignment embedding: {config.alignment_embedding}', flush=True)
    print(f'Transformer: {config.transformer_layers or "preset"} layers; '
          f'{config.transformer_heads or "preset"} heads; {config.attention_mode} attention; '
          f'radius={config.attention_radius}; position={config.positional_encoding}', flush=True)
    print(f'Learnable residual gates: {config.learnable_residual_gates}; '
          f'initial alpha/beta: {config.residual_gate_init}', flush=True)
    print(f'Gated fusion: {"enabled" if config.use_gated_fusion else "disabled"}', flush=True)
    print(f'Font adversarial: {"enabled" if config.font_adversarial else "disabled"}', flush=True)
    print(f'Balanced domain sampling: {config.balance_font_domains or config.font_adversarial}', flush=True)
    if config.alignment_embedding == 'character':
        print(f'Projected character/font dimensions: {config.character_projection_dim}/{config.font_projection_dim}', flush=True)
        print(f'Disentangled font mode: {config.disentangled_font_mode}; normal/adversarial weights: '
              f'{config.normal_font_weight}/{config.adversarial_font_weight}', flush=True)
        print(f'Font levels normal/adversarial: {config.normal_font_level}/{config.adversarial_font_level}; '
              f'pooling: {config.font_pooling}', flush=True)
        print(f'Adversarial pooling: {config.adversarial_font_pooling}; GRU hidden/layers: '
              f'{config.adversarial_gru_hidden_dim}/{config.adversarial_gru_layers}', flush=True)
        print(f'GRL lambda/schedule: {config.font_grl_lambda}/{config.font_grl_schedule}', flush=True)
    print(f'Local positive DTW weight: {config.local_positive_dtw_weight}', flush=True)
    print(f'Checkpoint selection: {config.checkpoint_selection}', flush=True)
    if config.font_adversarial:
        print(f'Font domains: {config.font_domain_names}', flush=True)
        print(f'Font feature source: {config.font_feature_source}; loss weight: {config.font_loss_weight}', flush=True)
        if config.font_feature_source == 'both':
            print(f'Font head weights local/context: {config.font_local_head_weight}/'
                  f'{config.font_context_head_weight}', flush=True)
        print(f'GRL lambda/schedule: {config.font_grl_lambda}/{config.font_grl_schedule}', flush=True)
        print(f'Font blank confidence: {config.font_blank_confidence}', flush=True)
        print(f'Font minimum ink pixels: {config.font_min_ink_pixels}', flush=True)
    for index in range(torch.cuda.device_count()):
        print(f'GPU {index}: {torch.cuda.get_device_name(index)}', flush=True)
    print(f'AMP: {"ON" if config.use_amp and device.type == "cuda" else "OFF"}', flush=True)
    print('=' * 60, flush=True)


def _print_epoch_summary(epoch, epochs, train_stats, val_stats, gradients, previous_best, improved,
                         latest_path, best_path):
    def value(item):
        return 'n/a' if item is None else f'{item:.4f}'
    def objective_details(stats):
        if stats['alignment_loss'] == 'soft_drop_dtw':
            print(f'  expected dropped real windows: {stats["dropped_real_windows_expected"]:.1f} '
                  f'({100*stats["dropped_real_fraction"]:.1f}%); '
                  f'ink coverage: {100*stats["matched_text_coverage"]:.1f}%', flush=True)
        if stats['space_tokens']:
            print(f'  transcript spaces: {stats["space_tokens"]}; expected skipped: '
                  f'{stats["space_skipped_expected"]:.1f} '
                  f'({100 * stats["space_skip_fraction"]:.1f}%)', flush=True)
        if stats['negative_loss_type'] == 'hybrid_typed':
            c = stats['corruption']
            print('POSITIVE', flush=True)
            print(f'  positive cost mean: {value(stats["positive_cost_mean"])}', flush=True)
            print('STRONG NEGATIVES', flush=True)
            print(f'  cost mean/min: {value(stats["strong_neg_cost_mean"])} / '
                  f'{value(stats["strong_neg_cost_min"])}', flush=True)
            print(f'  strong #1/#2 cost mean: {value(stats["strong_neg_1_cost_mean"])} / '
                  f'{value(stats["strong_neg_2_cost_mean"])}', flush=True)
            print(f'  target mean/success: {value(stats["strong_neg_target_mean"])} / '
                  f'{value(stats["strong_neg_target_success"])}', flush=True)
            print(f'  cost minus target / positive gap: '
                  f'{value(stats["strong_neg_target_margin_mean"])} / '
                  f'{value(stats["positive_vs_strong_gap"])}', flush=True)
            print(f'  rejection loss: {value(stats["strong_neg_loss"])}', flush=True)
            print('LOCAL SUBSTITUTION', flush=True)
            print(f'  wrong-letter loss: {value(stats["local_wrong_letter_loss"])}', flush=True)
            print(f'  wrong/correct probability at changed positions: '
                  f'{value(stats["wrong_letter_probability_mean"])} / '
                  f'{value(stats["correct_letter_probability_same_positions"])}', flush=True)
            print(f'  changed positions: {stats["changed_positions_count"]}', flush=True)
            print('ORDER NEGATIVE', flush=True)
            print(f'  cost/gap/loss/success: {value(stats["order_negative_cost"])} / '
                  f'{value(stats["positive_vs_order_gap"])} / {value(stats["order_loss"])} / '
                  f'{value(stats["order_success_rate"])}', flush=True)
            print('GENERATION', flush=True)
            for kind in ('strong_global', 'local_substitution', 'order_negative'):
                print(f'  {kind}: {c.get(kind + "_requested", 0)} requested / '
                      f'{c.get(kind + "_generated", 0)} generated / '
                      f'{c.get(kind + "_shortfall", 0)} shortfall', flush=True)
            print(f'  rejection reasons: '
                  f'{ {key: val for key, val in c.items() if key.startswith("rejected_")} }', flush=True)
            print('TOTAL', flush=True)
            print(f'  total loss: {value(stats["total_loss"])}', flush=True)
            return
        print(f'  positive cost min/max: {value(stats["positive_cost_min"])} / '
              f'{value(stats["positive_cost_max"])}', flush=True)
        print(f'  negative cost mean/min/max: {value(stats["negative_cost_mean"])} / '
              f'{value(stats["negative_cost_min"])} / {value(stats["negative_cost_max"])}', flush=True)
        print(f'  hard negative cost mean/min/max: {value(stats["hard_negative_cost_mean"])} / '
              f'{value(stats["hard_negative_cost_min"])} / {value(stats["hard_negative_cost_max"])}', flush=True)
        print(f'  target mean/min/max: {value(stats["negative_target_mean"])} / '
              f'{value(stats["negative_target_min"])} / {value(stats["negative_target_max"])}', flush=True)
        print(f'  fraction negatives above target: '
              f'{value(stats["fraction_negative_above_target"])}', flush=True)
        print(f'  hard-negative target success: '
              f'{value(stats["hard_negative_target_success_rate"])}', flush=True)
        print(f'  absolute negative loss: {value(stats["absolute_negative_loss"])}', flush=True)
        print(f'  ranking margin loss/accuracy/gap (diagnostic if aux=0): '
              f'{value(stats["ranking_margin_loss"])} / {value(stats["ranking_accuracy"])} / '
              f'{value(stats["negative_minus_positive_mean"])}', flush=True)
        print(f'  positive below target-min reference: {value(stats["fraction_positive_below_reference"])}', flush=True)
        c = stats['corruption']
        print(f'  generation requested/generated/shortfall: '
              f'{c.get("requested", 0)} / {c.get("generated", 0)} / {c.get("shortfall", 0)}', flush=True)
        print(f'  corruption severity / observed ratio: {value(stats["generator_severity"])} / '
              f'{value(stats["mean_corruption_ratio"])}', flush=True)
        print('  operation counts: ' + ', '.join(
            f'{op}={c.get("operation_" + op, 0)}' for op in
            ('substitute', 'adjacent', 'blocks', 'words', 'shift', 'shuffle')), flush=True)
        rejected = {key: amount for key, amount in c.items() if key.startswith('rejected_')}
        if rejected:
            print(f'  rejection reasons: {rejected}', flush=True)
    print('=' * 60, flush=True)
    print(f'EPOCH {epoch}/{epochs} SUMMARY', flush=True)
    print('', flush=True)
    print('TRAIN', flush=True)
    print(f'  total loss:        {value(train_stats["total"])}', flush=True)
    print(f'  positive DTW:      {value(train_stats["positive_dtw"])}', flush=True)
    print(f'  local DTW / weighted: {value(train_stats["local_positive_dtw"])} / '
          f'{value(train_stats["weighted_local_positive"])}', flush=True)
    if train_stats['font_loss'] is not None:
        print(f'  font CE / balanced accuracy / GRL: {value(train_stats["font_loss"])} / '
              f'{value(train_stats["font_balanced_accuracy"])} / '
              f'{value(train_stats["grl_coefficient"])}', flush=True)
        print(f'  font windows included: {train_stats["font_included_by_domain"]}', flush=True)
        print(f'  font windows excluded blank: {train_stats["font_excluded_blank_by_domain"]}', flush=True)
        print(f'  font windows excluded PAD: {train_stats["font_excluded_pad_by_domain"]}', flush=True)
    if train_stats['normal_font_loss'] is not None or train_stats['adversarial_font_loss'] is not None:
        print(f'  alignment-only / normal font / adversarial font: '
              f'{value(train_stats["alignment_total"])} / {value(train_stats["normal_font_loss"])} / '
              f'{value(train_stats["adversarial_font_loss"])}', flush=True)
        print(f'  normal / adversarial balanced accuracy / GRL: '
              f'{value(train_stats["normal_font_balanced_accuracy"])} / '
              f'{value(train_stats["adversarial_font_balanced_accuracy"])} / '
              f'{value(train_stats["grl_coefficient"])}', flush=True)
        print(f'  font windows included / blank excluded / PAD excluded: '
              f'{train_stats["font_included_by_domain"]} / '
              f'{train_stats["font_excluded_blank_by_domain"]} / '
              f'{train_stats["font_excluded_pad_by_domain"]}', flush=True)
    objective_details(train_stats)
    print(f'  SIGReg:            {value(train_stats["sigreg"]) if train_stats["sigreg"] is not None else "disabled"}', flush=True)
    print(f'  evaluated lines:   {train_stats["evaluated"]}', flush=True)
    print(f'  skipped lines:     {train_stats["skipped"]}', flush=True)
    print(f'  time:              {train_stats["seconds"]:.1f} s', flush=True)
    print('', flush=True)
    print('GRADIENTS', flush=True)
    for label, key in (('mean global norm', 'global_mean'), ('min global norm', 'global_min'),
                       ('max global norm', 'global_max'), ('CNN mean norm', 'cnn_mean'),
                       ('Transformer mean', 'transformer_mean'), ('Fusion mean', 'fusion_mean'),
                       ('Font head mean', 'font_mean')):
        print(f'  {label + ":":19}{gradients[key]:.4f}', flush=True)
    for label, key in (('Character projection', 'character_projection_mean'),
                       ('Font projection', 'font_projection_mean'),
                       ('Normal font head', 'normal_font_head_mean'),
                       ('Adversarial font head', 'adversarial_font_head_mean')):
        if gradients.get(key): print(f'  {label}: {gradients[key]:.4f}', flush=True)
    print('TRANSFORMER RESIDUALS', flush=True)
    for row in train_stats['residual_layers']:
        print(f'  layer {row["layer"]}: alpha={row["alpha"]:.4f} beta={row["beta"]:.4f} '
              f'gate grad={value(row["alpha_grad_norm"])}/{value(row["beta_grad_norm"])} '
              f'activation norms in/attn/ffn/out={value(row["input_norm"])}/'
              f'{value(row["attention_update_norm"])}/{value(row["ffn_update_norm"])}/'
              f'{value(row["output_norm"])}', flush=True)
    print('', flush=True)
    print('VALIDATION', flush=True)
    print(f'  total loss:        {value(val_stats["total"])}', flush=True)
    print(f'  positive DTW:      {value(val_stats["positive_dtw"])}', flush=True)
    print(f'  local DTW / weighted: {value(val_stats["local_positive_dtw"])} / '
          f'{value(val_stats["weighted_local_positive"])}', flush=True)
    if val_stats['font_loss'] is not None:
        print(f'  font CE / balanced accuracy: {value(val_stats["font_loss"])} / '
              f'{value(val_stats["font_balanced_accuracy"])}', flush=True)
    if val_stats['normal_font_loss'] is not None or val_stats['adversarial_font_loss'] is not None:
        print(f'  alignment-only / normal font / adversarial font (diagnostic): '
              f'{value(val_stats["alignment_total"])} / {value(val_stats["normal_font_loss"])} / '
              f'{value(val_stats["adversarial_font_loss"])}', flush=True)
        print(f'  normal/adversarial font balanced accuracy: '
              f'{value(val_stats["normal_font_balanced_accuracy"])} / '
              f'{value(val_stats["adversarial_font_balanced_accuracy"])}', flush=True)
    print('  alignment IoU/Dice/precision/recall: ' +
          ' / '.join(value(val_stats[key]) for key in
                     ('alignment_iou','alignment_dice','alignment_precision','alignment_recall')),
          flush=True)
    objective_details(val_stats)
    print(f'  evaluated lines:   {val_stats["evaluated"]}', flush=True)
    print(f'  skipped lines:     {val_stats["skipped"]}', flush=True)
    print(f'  time:              {val_stats["seconds"]:.1f} s', flush=True)
    print('', flush=True)
    print('BEST VALIDATION', flush=True)
    print(f'  previous:          {"n/a" if previous_best == float("inf") else value(previous_best)}', flush=True)
    print(f'  current:           {value(val_stats["total"])}', flush=True)
    print(f'  improved:          {"YES" if improved else "NO"}', flush=True)
    print('', flush=True)
    print('CHECKPOINT', flush=True)
    print(f'  latest: {latest_path}', flush=True)
    print(f'  best:   {best_path}', flush=True)
    print('=' * 60, flush=True)


def main(argv=None, epoch_callback=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--run-name',required=True)
    parser.add_argument('--output-root',default='Weights')
    parser.add_argument('--checkpoint-every',type=int,default=1,
                        help='Save latest every N epochs (best is always saved); default 1 for preemption safety')
    parser.add_argument('--device',default='auto')
    parser.add_argument('--max-batches',type=int,default=0,help='Explicit smoke cap on BOTH passes; 0=full splits')
    parser.add_argument('--split-manifest', help='Frozen train/val/test sample IDs for a fresh controlled run')
    parser.add_argument('--resume',help='New-format checkpoint; config must match (epochs may increase)')
    parser.add_argument('--restart-after-preemption', action='store_true',
                        help='SLURM requeue only: retry a run that has no complete checkpoint yet')
    parser.add_argument('--finetune',help='Load weights and saved splits, fresh optimizer; explicitly allow changed loss settings')
    parser.add_argument('--finetune-new-split', action='store_true',
                        help='Fine-tune on a new dataset/book population with fresh group splits; requires --finetune')
    parser.add_argument('--books', default=None,
                        help='Comma-separated books: A,B,C or named P-number folders; default discovers named books, otherwise A,B')
    for field in fields(Config):
        kwargs = dict(default=field.default)
        if isinstance(field.default,bool): kwargs['action']=argparse.BooleanOptionalAction
        else: kwargs['type']=type(field.default)
        parser.add_argument('--'+field.name.replace('_','-'),**kwargs)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    config = Config(**{f.name:getattr(args,f.name) for f in fields(Config)})
    if args.finetune:
        # A fine-tune inherits the checkpoint's training settings unless the
        # caller explicitly overrides them. Architecture checks below still
        # reject incompatible changes. The saved split is handled separately.
        source = torch.load(args.finetune, map_location='cpu', weights_only=False)
        source_values = dict(source['config'])
        explicit = {arg.split('=', 1)[0] for arg in raw_argv}
        inherited = Config(**source_values)
        config = replace(inherited, **{
            f.name: getattr(args, f.name) for f in fields(Config)
            if '--' + f.name.replace('_', '-') in explicit})
    config = resolve_preprocessing_mode(config)
    if args.split_manifest and (args.resume or args.finetune):
        raise ValueError('--split-manifest is for fresh runs; resume replays checkpoint membership')
    explicit_split_ids = None
    if args.split_manifest:
        explicit_split_ids = json.loads(Path(args.split_manifest).read_text())
        if set(explicit_split_ids) != {'train', 'val', 'test'} or any(
                not isinstance(explicit_split_ids[name], list) for name in ('train', 'val', 'test')):
            raise ValueError('Split manifest must contain train, val and test ID lists')
    negative_controls = {'--negative-count', '--negative-margin', '--negative-severity',
                         '--negative-operations', '--negative-seed', '--negative-warmup-epochs',
                         '--negative-curriculum-epochs', '--negative-loss-type',
                         '--negative-target-min', '--negative-target-max', '--negative-softness',
                         '--negative-target-mode', '--negative-target-min-ratio',
                         '--negative-target-max-ratio',
                         '--hard-negative-k', '--ranking-aux-weight',
                         '--wrong-letter-unlikelihood-weight', '--strong-negative-count',
                         '--local-substitution-count', '--order-negative-count',
                         '--strong-negative-weight', '--wrong-letter-weight',
                         '--order-negative-weight', '--strong-negative-severity',
                         '--local-substitution-severity', '--order-margin'}
    if (config.negative_dtw_weight == 0
            and config.negative_loss_type != 'hybrid_typed'
            and not any(arg.split('=', 1)[0] == '--negative-dtw-weight' for arg in raw_argv)
            and any(arg.split('=', 1)[0] in negative_controls for arg in raw_argv)):
        raise ValueError('Negative settings were supplied, but negative DTW weight is 0; '
                         'pass --negative-dtw-weight > 0 or explicitly pass 0 for a no-negative control')
    config.fusion_mode, gated = validate_fusion_config(config.fusion_mode, config.use_gated_fusion)
    config.use_gated_fusion = int(gated)
    if args.resume and args.finetune:
        raise ValueError('--resume and --finetune are mutually exclusive')
    if args.restart_after_preemption and args.resume:
        raise ValueError('--restart-after-preemption cannot be combined with --resume')
    if args.finetune_new_split and not args.finetune:
        raise ValueError('--finetune-new-split requires --finetune')
    books = tuple(part.strip().upper() for part in args.books.split(',')) if args.books else None
    if books is not None and (not books or len(set(books)) != len(books) or any(
            book not in {'A', 'B', 'C'} and not re.fullmatch(r'P[0-9]+', book) for book in books)):
        raise ValueError('--books must list distinct books from A,B,C or P-number folders')
    preflight_loaders = None
    if (config.font_adversarial or config.disentangled_font_mode != 'disabled') and not args.resume:
        source_ids = (source['split_ids'] if args.finetune and not args.finetune_new_split
                      else explicit_split_ids)
        preflight_loaders = build_loaders(args.dataset, config, source_ids, books=books)
        config.font_domain_names = ','.join(_training_domains(preflight_loaders[0].dataset))
    elif (config.font_adversarial or config.disentangled_font_mode != 'disabled') and args.resume and not config.font_domain_names:
        header = torch.load(args.resume, map_location='cpu', weights_only=False)
        config.font_domain_names = header['config'].get('font_domain_names', '')
    validate_objective(config)
    if args.max_batches < 0 or args.checkpoint_every < 1 or Path(args.run_name).name != args.run_name:
        raise ValueError('Use a simple run name and nonnegative smoke cap')
    rank,world,local_rank = [int(os.environ.get(k,d)) for k,d in [('RANK','0'),('WORLD_SIZE','1'),('LOCAL_RANK','0')]]
    if world > 1 and args.device == 'auto' and not torch.cuda.is_available():
        raise RuntimeError('DDP requested multiple ranks, but CUDA is unavailable; refusing CPU fallback')
    if world > 1 and args.device == 'auto' and torch.cuda.device_count() < world:
        raise RuntimeError(f'DDP requested {world} ranks, but only {torch.cuda.device_count()} GPUs are visible')
    device = resolve_device(args.device, local_rank)
    if world > 1 and device.type != 'cuda':
        raise RuntimeError('Multi-rank training requires CUDA; refusing to start DDP on CPU')
    if device.type=='cuda': torch.cuda.set_device(device)
    if world>1: dist.init_process_group('nccl' if device.type=='cuda' else 'gloo')
    random.seed(config.seed+rank)
    np.random.seed(config.seed+rank)
    torch.manual_seed(config.seed+rank)
    output_dir = Path(args.output_root)/args.run_name
    if args.restart_after_preemption:
        if int(os.environ.get('SLURM_RESTART_COUNT', '0')) < 1:
            raise ValueError('--restart-after-preemption requires a requeued SLURM job')
        if output_dir.exists():
            allowed = {'split_manifest.json', 'history.json',
                       'checkpoint_latest.tmp', 'checkpoint_best.tmp'}
            unexpected = sorted(p.name for p in output_dir.iterdir() if p.name not in allowed)
            if unexpected:
                raise FileExistsError(f'Refusing first-epoch retry in {output_dir}: '
                                      f'unexpected files {unexpected}; use --resume for a checkpoint')
    elif output_dir.exists() and not args.resume:
        raise FileExistsError(f'Refusing to overwrite run {output_dir}; use a new run name')
    if world>1: dist.barrier()
    if rank==0: output_dir.mkdir(parents=True,exist_ok=bool(args.resume or args.restart_after_preemption))
    if world>1: dist.barrier()
    start,best,saved = 0,float('inf'),None
    if args.resume or args.finetune:
        model,text,saved_config,saved = load_checkpoint(args.resume or args.finetune,device)
        if args.resume and saved.get('dataset') and Path(saved['dataset']).resolve() != Path(args.dataset).resolve():
            raise ValueError('Resume dataset differs from checkpoint; use a fresh run for a different dataset')
        expected,actual = asdict(saved_config),asdict(config)
        expected.pop('epochs')
        actual.pop('epochs')
        if args.resume:
            if expected != actual:
                raise ValueError('Resume configuration differs from checkpoint; use --finetune for changed losses')
            start,best = saved['epoch'],saved['best_val']
        else:
            allowed = {f.name for f in fields(Config) if f.name.startswith(('negative_', 'sigreg_'))}
            allowed |= {'alignment_objective','ctc_blank_logit','alphabet_inventory','position_prior',
                        'positive_dtw_weight','dtw_gamma','vertical_penalty','horizontal_penalty',
                        'competition_temperature','dtw_cost_mode','disable_horizontal_when_feasible',
                        'dtw_normalization','hard_negative_k','ranking_aux_weight',
                        'wrong_letter_unlikelihood_weight','space_mode','space_skip_penalty_ratio',
                        'font_adversarial','font_loss_weight','font_grl_lambda',
                        'font_grl_schedule','font_feature_source',
                        'font_classifier_hidden_dim','font_domain_names',
                        'font_blank_confidence','font_min_ink_pixels','balance_font_domains',
                        'local_positive_dtw_weight','checkpoint_selection'}
            changed = {key for key in expected if expected[key] != actual[key]}
            if changed - allowed:
                raise ValueError(f'Fine-tuning may change losses only, not architecture/data: {sorted(changed-allowed)}')
            if changed & {'font_adversarial', 'font_feature_source',
                          'font_classifier_hidden_dim', 'font_domain_names'}:
                if saved_config.font_adversarial:
                    raise ValueError('Changing an existing trained font classifier requires a separate run')
                new_model = build_model(config, initialize=False).to(device)
                missing, unexpected = new_model.load_state_dict(model.state_dict(), strict=False)
                if unexpected or any(not key.startswith('font_classifiers.') for key in missing):
                    raise ValueError(f'Fine-tune weight mismatch: missing={missing}, unexpected={unexpected}')
                model = new_model
                if rank == 0:
                    print('Fine-tuning: restored CNN, Transformer and fusion; '
                          'initialized only new font classifier; optimizer starts fresh.', flush=True)
    else:
        model = build_model(config).to(device)
        text_dim = config.character_projection_dim if config.alignment_embedding == 'character' else config.embedding_dim
        text = build_text_embedding(config).to(device)
    model_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if args.resume and books is None and not config.additional_datasets:
        books = tuple(saved['selected_books']) if saved.get('selected_books') else None
    if args.resume and saved.get('selected_books') and not config.additional_datasets and tuple(saved['selected_books']) != books:
        raise ValueError('Resume books differ from checkpoint')
    if args.finetune and args.finetune_new_split and books is None:
        raise ValueError('--finetune-new-split requires an explicit --books selection')
    source_splits = (saved['split_ids'] if saved and not args.finetune_new_split
                     else explicit_split_ids)
    loaders = preflight_loaders or build_loaders(args.dataset,config,source_splits,books=books)
    train_loader,val_loader,_test_loader = loaders  # Never iterate test during training.
    if (config.font_adversarial or config.disentangled_font_mode != 'disabled') and config.font_domain_names.split(',') != _training_domains(train_loader.dataset):
        raise ValueError('Saved font-domain vocabulary differs from the training split')
    if not len(train_loader.dataset) or not len(val_loader.dataset):
        raise ValueError('Training and validation need nonempty group splits')
    if config.checkpoint_selection == 'cross_font_dice':
        from PIL import Image
        annotated = 0
        for record in val_loader.dataset.records:
            sides = record['sides']
            if len(sides) != 2 or any(not side.get('mask') for side in sides):
                continue
            domains = [side.get('domain_id') or record.get('book_id') for side in sides]
            if domains[0] == domains[1]:
                continue
            if all(bool((np.asarray(Image.open(side['mask']).convert('L')) >= 128).any())
                   for side in sides):
                annotated += 1
        if not annotated:
            raise ValueError('cross_font_dice checkpoint selection requires annotated '
                             'cross-font positive validation pairs')
    split_ids = {name:[r['sample_id'] for r in loader.dataset.records]
                 for name,loader in zip(('train','val','test'),loaders)}
    if not args.resume:
        text.letter_evidence_prior = fit_letter_prior(
            train_loader.dataset.records, config.alphabet_inventory,
            include_spaces=config.space_mode == 'optional')
        if config.text_embedding_mode == 'dct':
            unsupported = set(text.letter_evidence_prior['vocabulary']) - set(text.alphabet)
            if unsupported:
                raise ValueError(f'Training alphabet outside fixed DCT inventory: {sorted(unsupported)}')
        text.letter_evidence_prior['train_ids_sha256'] = hashlib.sha256(
            json.dumps(split_ids['train'], sort_keys=True).encode()).hexdigest()
    k, uniform_nll, target_min, target_max = resolved_negative_targets(config, text)
    target_reference = dict(mode=config.negative_target_mode, effective_alphabet_size=k,
                            uniform_nll=uniform_nll, resolved_min=target_min,
                            resolved_max=target_max)
    sampler = (BalancedDomainSampler(train_loader.dataset, config.seed, rank, world,
                                     config.batch_size)
               if config.font_adversarial or config.balance_font_domains else
               DistributedSampler(train_loader.dataset, seed=config.seed, shuffle=True) if world > 1 else None)
    if sampler is not None:
        train_loader = DataLoader(train_loader.dataset,batch_size=config.batch_size,sampler=sampler,
                                  num_workers=config.num_workers,collate_fn=partial(
                                      collate_samples, variable_images=config.variable_width_images))
    if world > 1:
        model = DistributedDataParallel(model,device_ids=[device.index] if device.type=='cuda' else None)
    optimizer = torch.optim.Adam(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    if args.resume:
        optimizer.load_state_dict(saved['optimizer'])
        states = saved.get('rng_states', [])
        if len(states) == world:
            state = states[rank]
            random.setstate(state['python']); np.random.set_state(state['numpy'])
            torch.set_rng_state(state['torch'])
            if device.type == 'cuda': torch.cuda.set_rng_state(state['cuda'], device)
            if device.type == 'mps' and state.get('mps') is not None:
                torch.mps.set_rng_state(state['mps'])
            if train_loader.generator is not None and state['loader'] is not None:
                train_loader.generator.set_state(state['loader'])
        elif rank == 0:
            print('WARNING: legacy checkpoint lacks matching per-rank RNG states; resume is not bit-exact.', flush=True)
    history_path = output_dir/'history.json'
    history = json.loads(history_path.read_text()) if args.resume and history_path.exists() else []
    if args.resume:
        # A preemption can occur after history was written but before the next
        # checkpoint was atomically replaced. The checkpoint is authoritative.
        history = [entry for entry in history if entry['epoch'] <= start]
        if rank == 0 and history_path.exists():
            history_path.write_text(json.dumps(history, indent=2))
    if rank==0:
        _print_dataset_summary(args, config, loaders, text)
        if args.finetune:
            print('FINE-TUNING', flush=True)
            print(f'  source checkpoint: {Path(args.finetune).resolve()}', flush=True)
            print(f'  source epoch: {saved["epoch"]}', flush=True)
            print(f'  source split reused: {not args.finetune_new_split}', flush=True)
            print(f'  selected books: {",".join(books) if books else "default A,B"}', flush=True)
            print(f'  local positive DTW weight: {config.local_positive_dtw_weight}', flush=True)
        _print_runtime(device, world, rank, config)
        print('CONFIG',json.dumps(asdict(config),sort_keys=True),flush=True)
        print('SPLITS',{name:len(ids) for name,ids in split_ids.items()},flush=True)
        (output_dir/'split_manifest.json').write_text(json.dumps(split_ids,indent=2))
    elif world > 1:
        print(f'DDP rank {rank} -> {device}', flush=True)
    for epoch in range(start+1,config.epochs+1):
        if sampler: sampler.set_epoch(epoch)
        if rank == 0:
            print('=' * 60, flush=True)
            print(f'Epoch {epoch} / {config.epochs}', flush=True)
            print('=' * 60, flush=True)
        train_stats = train_one_epoch(model,text,train_loader,optimizer,config,device,args.max_batches,
                                      epoch,config.epochs,rank)
        if world>1: dist.barrier()
        result = [None]
        if rank==0:
            try:
                raw = model.module if world>1 else model
                val_stats = validate_one_epoch(raw,text,val_loader,config,device,args.max_batches,
                                               epoch,config.epochs,rank)
                if val_stats['total'] is None: raise ValueError('Validation has no nonempty cleaned transcripts')
                result[0] = dict(stats=val_stats)
            except Exception as exc:
                result[0] = dict(error=f'{type(exc).__name__}: {exc}')
        if world>1: dist.broadcast_object_list(result,src=0)
        if 'error' in result[0]: raise RuntimeError(result[0]['error'])
        val_stats = result[0]['stats']
        previous_best = best
        selection_score = val_stats['cross_font_dice'] if config.checkpoint_selection == 'cross_font_dice' else val_stats['total']
        if selection_score is None:
            raise ValueError('Selected validation metric is unavailable')
        if config.checkpoint_selection == 'cross_font_dice':
            selection_score = -selection_score
        improved = selection_score < best
        best = min(best, selection_score)
        rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                   cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                   mps=torch.mps.get_rng_state() if device.type == 'mps' else None,
                   loader=train_loader.generator.get_state() if train_loader.generator is not None else None)
        rng_states = [None] * world
        if world > 1: dist.all_gather_object(rng_states, rng)
        else: rng_states[0] = rng
        if rank==0:
            entry = dict(epoch=epoch,train=train_stats,validation=val_stats,
                         gradients=train_stats.get('gradients', {}),
                         model_parameter_count=model_parameter_count)
            history.append(entry)
            history_path.write_text(json.dumps(history,indent=2))
            kwargs = dict(selection_metric='validation.total',selection_population=val_stats['population'],
                          dataset=str(Path(args.dataset).resolve()),max_batches=args.max_batches,metrics=entry,
                          history=list(history),
                          rng_states=rng_states, run_mode='finetune' if args.finetune else 'resume' if args.resume else 'fresh',
                          source_checkpoint=args.finetune or args.resume,
                          source_config=saved['config'] if saved else None,
                          selected_books=list(loaders[0].dataset.selected_books) if loaders[0].dataset.source_layout else None,
                          dataset_roots=list(loaders[0].dataset.source_roots),
                          split_manifest_source=str(Path(args.split_manifest).resolve()) if args.split_manifest else None,
                          source_split_manifest_sha256=saved.get('split_manifest_sha256') if saved else None,
                          negative_target_reference=target_reference)
            kwargs['checkpoint_every'] = args.checkpoint_every
            objective_keys = (('positive_cost_mean', 'strong_neg_cost_mean', 'strong_neg_1_cost_mean',
                               'strong_neg_2_cost_mean', 'strong_neg_target_mean',
                               'strong_neg_target_success', 'strong_neg_loss',
                               'local_wrong_letter_loss', 'wrong_letter_probability_mean',
                               'correct_letter_probability_same_positions', 'changed_positions_count',
                               'order_negative_cost', 'positive_vs_order_gap', 'order_loss',
                               'order_success_rate', 'corruption', 'skip_reasons')
                              if config.negative_loss_type == 'hybrid_typed' else
                              ('negative_training_enabled', 'negative_objective', 'ranked_lines',
                               'ranking_candidates', 'ranking_accuracy', 'negative_gap_mean',
                               'negative_cost_mean', 'negative_cost_min', 'negative_cost_max',
                               'hard_negative_cost_mean', 'hard_negative_cost_min',
                               'hard_negative_cost_max', 'negative_target_mean', 'negative_target_min',
                               'negative_target_max', 'absolute_negative_loss', 'ranking_margin_loss',
                               'negative_target_success_rate', 'hard_negative_target_success_rate',
                               'corruption', 'skip_reasons'))
            print('OBJECTIVE', json.dumps({phase: {key: stats[key] for key in objective_keys}
                  for phase, stats in [('train', train_stats), ('validation', val_stats)]}), flush=True)
            if epoch % args.checkpoint_every == 0 or epoch == config.epochs:
                save_checkpoint(output_dir/'checkpoint_latest.pt',model,optimizer,epoch,best,config,text,split_ids,**kwargs)
            if improved: save_checkpoint(output_dir/'checkpoint_best.pt',model,optimizer,epoch,best,config,text,split_ids,**kwargs)
            _print_epoch_summary(epoch, config.epochs, train_stats, val_stats, entry['gradients'],
                                 previous_best,
                                 improved, output_dir/'checkpoint_latest.pt', output_dir/'checkpoint_best.pt')
            if epoch_callback is not None:
                epoch_callback(entry)
        if world>1: dist.barrier()
    if world>1: dist.destroy_process_group()
    return output_dir


if __name__=='__main__':
    main()
