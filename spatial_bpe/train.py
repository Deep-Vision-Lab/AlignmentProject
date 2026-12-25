"""Train the spatial BPE encoder with segmental alignment and optional shifted negatives.

    torchrun --nproc_per_node=2 -m spatial_bpe.train --experiment E0 --roots ... --output Weights/run
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import subprocess
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from spatial_bpe.alignment import SHIFTS, alignment_loss
from spatial_bpe.config import SpatialBPEConfig, experiment
from spatial_bpe.data import DEFAULT_SPLITS, LineDataset, collate, load_split_records, transcript
from spatial_bpe.diagnostics import collapse_loss
from spatial_bpe.encoder import SpatialEncoder, parameter_counts
from spatial_bpe.text import FrozenBPETargets

FORMAT = 'spatial_bpe_v1'


class TrainingModel(nn.Module):
    """Encoder and loss in one forward, so DDP sees every parameter including the projection."""

    def __init__(self, encoder, targets):
        super().__init__()
        self.encoder, self.targets = encoder, targets

    def forward(self, images, blank, texts):
        return alignment_loss(self.encoder(images), self.encoder.projection, texts, self.targets,
                              blank, self.encoder.config)


def save_checkpoint(path, encoder, targets, optimizer, epoch, best, history, split_file):
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False,
                            cwd=Path(__file__).parent).stdout.strip()
    payload = dict(format=FORMAT, config=asdict(encoder.config), model=encoder.state_dict(),
                   text=targets.state(), optimizer=optimizer.state_dict() if optimizer else None,
                   epoch=epoch, best=best, history=history, split_file=Path(split_file).name,
                   commit=commit, parameters=parameter_counts(encoder))
    path, temporary = Path(path), Path(path).with_suffix('.tmp')
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, device='cpu', text=False):
    """Return (encoder, targets or None, payload). Image-only inference leaves text=False."""
    saved = torch.load(path, map_location='cpu', weights_only=False)  # project-written file
    if saved.get('format') != FORMAT:
        raise ValueError(f'{path} is not a {FORMAT} checkpoint')
    encoder = SpatialEncoder(SpatialBPEConfig(**saved['config']))
    encoder.load_state_dict(saved['model'], strict=True)
    targets = FrozenBPETargets.from_state(saved['text']).to(device) if text else None
    return encoder.to(device).eval(), targets, saved


def _reduce(values, device, distributed):
    total = torch.tensor(values, dtype=torch.float32 if device.type == 'mps' else torch.float64, device=device)
    if distributed:
        dist.all_reduce(total)
    return total.tolist()


def run_epoch(model, loader, device, config, optimizer=None, max_batches=0, distributed=False):
    """Line-averaged loss, plus counts of every line that could not be supervised."""
    training = optimizer is not None
    model.train(training)
    totals, problems, examples, norms = [0., 0., 0.], collections.Counter(), {}, []
    extra = [0.] * (2 + len(SHIFTS))
    amp = config.use_amp and device.type == 'cuda'
    for number, batch in enumerate(loader):
        if max_batches and number >= max_batches:
            break
        with torch.set_grad_enabled(training), torch.autocast(device.type if amp else 'cpu',
                                                              dtype=torch.bfloat16, enabled=amp):
            loss, report = model(batch['image'].to(device, non_blocking=True),
                                 batch['blank'].to(device), batch['text'])
        for index, (reason, detail) in report['problems'].items():
            problems[reason] += 1
            examples.setdefault(reason, dict(id=batch['id'][index], detail=detail))
        if training:
            objective = loss
            if distributed:  # weight ranks by usable lines, since DDP averages their gradients
                used = _reduce([report['used']], device, True)[0]
                objective = loss * report['used'] * dist.get_world_size() / max(1., used)
            if not torch.isfinite(objective):
                raise FloatingPointError(f'Nonfinite loss for lines {batch["id"]}')
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            if not torch.isfinite(norm):
                raise FloatingPointError(f'Nonfinite gradient for lines {batch["id"]}')
            norms.append(float(norm))
            optimizer.step()
        totals[0] += sum(report['line_losses'])
        totals[1] += report['used']
        totals[2] += report['lines']
        if 'shift_counts' in report:
            batch_stats = [report['positive_sum'], report['shift_sum'], *report['shift_counts']]
            extra = [x + y for x, y in zip(extra, batch_stats)]
    reasons = ('no_content', 'contains_unk', 'infeasible_path')
    summed = _reduce(totals + [problems[r] for r in reasons], device, distributed)
    metrics = {}
    if config.shift_weight:
        pos, shift, *counts = _reduce(extra, device, distributed)
        metrics = dict(positive_loss=pos / summed[1] if summed[1] else math.nan,
                       shift_loss=shift / summed[1] if summed[1] else math.nan,
                       shift_counts=dict(zip(SHIFTS, map(int, counts))))
    return dict(**metrics, loss=summed[0] / summed[1] if summed[1] else math.nan, used=int(summed[1]), lines=int(summed[2]),
                unsupervised={r: int(n) for r, n in zip(reasons, summed[3:]) if n}, examples=examples,
                grad_norm=float(np.mean(norms)) if norms else None)


def _loader(records, encoder, config, training, distributed, rank, world, workers):
    data = LineDataset(records, encoder.config, encoder.geometry)
    sampler = None
    if distributed and training:
        sampler = DistributedSampler(data, world, rank, shuffle=True, seed=config.seed, drop_last=True)
    elif distributed:  # no repeated lines in validation
        data = Subset(data, range(rank, len(data), world))
    return DataLoader(data, batch_size=config.batch_size, shuffle=training and sampler is None, sampler=sampler,
                      num_workers=workers, collate_fn=collate, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(config.seed)), sampler


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--experiment', default='E0', choices=['E0', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6'])
    parser.add_argument('--roots', nargs='+', required=True)
    parser.add_argument('--split-file', default=str(DEFAULT_SPLITS))
    parser.add_argument('--text-artifact', default=str(DEFAULT_SPLITS.parents[1] / 'spatial_bpe'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true', help='continue from checkpoint_latest.pt if present')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-batches', type=int, default=0, help='smoke tests only')
    parser.add_argument('--set', nargs='*', default=[], metavar='FIELD=VALUE',
                        help='override any configuration field, e.g. segment_max=32 cnn_strides=2,2')
    args = parser.parse_args(argv)
    known, overrides = {f.name: getattr(SpatialBPEConfig(), f.name) for f in fields(SpatialBPEConfig)}, {}
    for item in args.set:
        name, _, value = item.partition('=')
        if name not in known or not value:
            parser.error(f'Unknown or empty setting: {item}')
        default = known[name]
        overrides[name] = (value.lower() in {'1', 'true', 'yes'} if isinstance(default, bool)
                           else tuple(int(v) for v in value.split(',')) if isinstance(default, tuple)
                           else type(default)(value))
    return args, experiment(args.experiment, **overrides)


def main(argv=None):
    args, config = parse_arguments(argv)
    world, rank = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0))
    distributed = world > 1
    if args.device != 'auto':
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
        torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    random.seed(config.seed), np.random.seed(config.seed), torch.manual_seed(config.seed)
    records, _ = load_split_records(args.roots, args.split_file)
    targets = FrozenBPETargets.load(args.text_artifact)
    encoder = SpatialEncoder(config)
    latest = Path(args.output) / 'checkpoint_latest.pt'
    if latest.exists() and not args.resume:
        raise FileExistsError(f'{latest} exists; pass --resume or choose another --output')
    model = TrainingModel(encoder, targets).to(device)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    start, best, history = 1, math.inf, []
    if latest.exists():
        _, _, saved = load_checkpoint(latest)
        if SpatialBPEConfig(**saved['config']) != replace(config, epochs=saved['config']['epochs']):
            raise ValueError('Resume configuration differs from the checkpoint')
        encoder.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        start, best, history = saved['epoch'] + 1, saved['best'], saved['history']
    if distributed:
        model = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None)
    train, sampler = _loader(records['train'], encoder, config, True, distributed, rank, world, config.num_workers)
    val, _ = _loader(records['val'], encoder, config, False, distributed, rank, world, config.num_workers)
    if rank == 0:
        # A loss that settles at this value means every segment has the same embedding.
        floor = {name: round(collapse_loss([transcript(r['side']) for r in records[name]], targets), 4)
                 for name in ('train', 'val') if records[name]}
        details = dict(config=asdict(config), parameters=parameter_counts(encoder), device=str(device),
                       world=world, lines={k: len(v) for k, v in records.items()})
        details['positive_collapse_loss' if config.shift_weight else 'collapse_loss'] = floor
        print(json.dumps(details), flush=True)
    for epoch in range(start, config.epochs + 1):
        if sampler:
            sampler.set_epoch(epoch)
        began = time.monotonic()
        row = dict(epoch=epoch, train=run_epoch(model, train, device, config, optimizer, args.max_batches, distributed),
                   val=run_epoch(model, val, device, config, None, args.max_batches, distributed))
        row['seconds'] = round(time.monotonic() - began, 1)
        history.append(row)
        if rank == 0:
            print(json.dumps(row, ensure_ascii=False), flush=True)
            improved = row['val']['loss'] < best
            best = min(best, row['val']['loss']) if row['val']['used'] else best
            for name in ['checkpoint_latest.pt'] + ['checkpoint_best.pt'] * improved:
                save_checkpoint(Path(args.output) / name, encoder, targets, optimizer, epoch, best, history, args.split_file)
    if distributed:
        dist.destroy_process_group()
    return history


if __name__ == '__main__':
    main()
