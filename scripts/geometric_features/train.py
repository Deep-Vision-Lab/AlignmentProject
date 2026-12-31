"""The four controlled experiments: {grayscale, geometry8} x {soft cross entropy, Soft-DTW}.

    torchrun --standalone --nproc_per_node=2 -m scripts.geometric_features.train --experiment G2_geometry8_ce

Only the input channels and the objective differ. Data order, initialization of every
shape-compatible parameter, optimizer and schedule (constant learning rate) are identical.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from scripts.synthetic_ground_truth.labels import CONFIG, DATA, ROOT, TEXT
from scripts.synthetic_ground_truth.train import (TUNABLE, PositionModel, collapse_statistics, overfit_subset,
                                                  soft_cross_entropy, verified_rows)
from spatial_bpe.config import SpatialBPEConfig
from spatial_bpe.encoder import SpatialEncoder, extract_windows, parameter_counts
from spatial_bpe.text import FrozenBPETargets
from spatial_bpe.train import load_checkpoint, save_checkpoint

from .data import Lines, verified_features
from .dtw_align import sequence_loss
from .features import CHANNELS
from .generate import OUTPUT as FEATURES
from .metrics import KEYS, finish, measure

EXPERIMENTS = dict(G0_gray_ce=("grayscale", "ce"), G1_gray_dtw=("grayscale", "dtw"),
                   G2_geometry8_ce=("geometry8", "ce"), G3_geometry8_dtw=("geometry8", "dtw"))
WEIGHTS = ROOT / "Weights" / "geometric_features"
DTW = dict(gamma=0.05, prior=0.15)  # the preserved defaults of dtw.py


def build_encoder(config):
    """Every shape-compatible parameter comes from the same seeded grayscale encoder."""
    torch.manual_seed(config.seed)
    encoder = SpatialEncoder(replace(config, input_mode="grayscale"))
    if config.input_mode == "grayscale":
        return encoder
    shared = encoder.state_dict()
    encoder = SpatialEncoder(config)
    first = "cnn.layers.0.weight"
    # PyTorch's own Conv2d initialization, uniform in +-1/sqrt(fan_in), from a dedicated generator.
    weight = encoder.state_dict()[first]
    bound = 1.0 / math.sqrt(weight[0].numel())
    generator = torch.Generator().manual_seed(config.seed + 1)
    shared[first] = torch.empty_like(weight).uniform_(-bound, bound, generator=generator)
    encoder.load_state_dict(shared)
    return encoder


def objective_sum(objective, cosine, batch, config, dtw):
    """(sum of the loss, number of positions it covers, skipped lines)."""
    if objective == "ce":
        total, used = soft_cross_entropy(cosine, batch["column_vocab"], batch["column_valid"], config.temperature)
        return total, used, 0
    return sequence_loss(cosine, batch["column_valid"], batch["rows"], batch["tokens"], config.temperature, **dtw)


def run_epoch(model, loader, device, config, objective, dtw, optimizer=None, max_batches=0, distributed=False):
    training = optimizer is not None
    model.train(training)
    amp = config.use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    total, kept, norms = defaultdict(float), [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for number, batch in enumerate(loader):
        if max_batches and number >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.set_grad_enabled(training), torch.autocast(
                "cuda" if amp else "cpu", dtype=torch.bfloat16, enabled=amp):
            cosine, z = model(batch["image"])
        with torch.set_grad_enabled(training):
            loss, used, skipped = objective_sum(objective, cosine, batch, config, dtw)
        if training:
            count = torch.tensor(float(used), dtype=torch.float64, device=device)
            if distributed:
                dist.all_reduce(count)
            # DDP averages gradients over ranks; this makes the result the mean over all positions.
            mean = loss * (dist.get_world_size() if distributed else 1) / count.clamp_min(1.0).item()
            optimizer.zero_grad(set_to_none=True)
            mean.backward()
            norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip,
                                                        error_if_nonfinite=True)))
            optimizer.step()
        total["loss"] += float(loss.detach())
        total["loss_positions"] += used
        total["skipped_lines"] += skipped
        for k, v in measure(cosine.detach(), z.detach(), batch, config.temperature).items():
            total[k] += v
        if len(kept) < 8:
            pick = torch.nonzero(batch["column_valid"].flatten()).flatten()
            pick = pick[torch.linspace(0, len(pick) - 1, min(256, len(pick)), device=device).long()]
            kept.append((z.detach().float().flatten(0, 1)[pick].cpu(),
                         batch["column_vocab"].flatten(0, 1)[pick].argmax(1).cpu()))
    keys = ("loss", "loss_positions", "skipped_lines", *KEYS)
    values = torch.tensor([total[k] for k in keys], dtype=torch.float64, device=device)
    if distributed:
        dist.all_reduce(values)
    total = dict(zip(keys, values.tolist()))
    loss = total["loss"] / max(1.0, total["loss_positions"])
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    row = dict(loss=loss, **finish(total), skipped_lines=int(total["skipped_lines"]),
               **collapse_statistics(*map(torch.cat, zip(*kept))))
    if device.type == "cuda":
        row["gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    if training:
        row.update(grad_norm=float(np.mean(norms)), grad_norm_max=float(np.max(norms)))
    return row


@torch.no_grad()
def channel_statistics(encoder, batch, device):
    """Per input channel: activation of the data and strength of the first convolution's weights."""
    images = batch["image"].to(device)
    names = CHANNELS if encoder.config.input_mode == "geometry8" else ("grayscale",)
    windows = extract_windows(images, encoder.config.window_width, encoder.config.window_stride)
    maps = encoder.cnn(windows.flatten(0, 1).float())
    weight = encoder.cnn.layers[0].weight
    return dict(
        input={n: dict(mean=float(images[:, i].mean()), nonzero=float((images[:, i] != 0).float().mean()),
                       first_conv_weight_norm=float(weight[:, i].norm())) for i, n in enumerate(names)},
        cnn_output_abs_mean=[float(v) for v in maps.abs().mean((0, 2, 3))])


def loader_for(dataset, config, training, distributed, rank, world):
    sampler = None
    if distributed and training:
        sampler = DistributedSampler(dataset, world, rank, shuffle=True, seed=config.seed, drop_last=True)
    elif distributed:
        dataset = Subset(dataset, range(rank, len(dataset), world))
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=training and sampler is None, sampler=sampler,
                      num_workers=config.num_workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=config.num_workers > 0,
                      generator=torch.Generator().manual_seed(config.seed)), sampler


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--features", type=Path, default=FEATURES)
    p.add_argument("--output", type=Path, help=f"default {WEIGHTS}/<experiment>")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-batches", type=int, default=0, help="smoke tests only")
    p.add_argument("--overfit", type=int, default=0, metavar="N")
    p.add_argument("--holdout-font", type=int, default=-1, metavar="K",
                   help="0-4: never train on this font; validation still reports it")
    p.add_argument("--gamma", type=float, default=DTW["gamma"])
    p.add_argument("--position-prior", type=float, default=DTW["prior"])
    p.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE", help=", ".join(TUNABLE))
    args = p.parse_args(argv)
    overrides = {}
    for item in args.set:
        name, _, value = item.partition("=")
        if name not in TUNABLE or not value:
            p.error(f"Cannot set {item!r}. Allowed: {', '.join(TUNABLE)}")
        kind = type(getattr(CONFIG, name))
        overrides[name] = value.lower() in {"1", "true", "yes"} if kind is bool else kind(value)
    mode, args.objective = EXPERIMENTS[args.experiment]
    args.output = args.output or WEIGHTS / args.experiment
    return args, replace(CONFIG, input_mode=mode, **overrides)


def main(argv=None):
    args, config = parse_arguments(argv)
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    distributed = world > 1
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        # PyTorch 2.0's oneDNN returns wrong, run-to-run varying gradients for the first convolution
        # here (seen on AMD EPYC). GPU training uses cuDNN and does not pass through it.
        torch.backends.mkldnn.enabled = False
    if distributed:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    random.seed(config.seed), np.random.seed(config.seed)
    rows = verified_rows(args.data)
    if config.input_mode == "geometry8":
        verified_features(args.features, args.data)
    split = {name: [r for r in rows if r["split"] == name] for name in ("train", "val")}
    if args.holdout_font >= 0:
        split["train"] = [r for r in split["train"] if r["font"] != args.holdout_font]
    if args.overfit:
        split = dict.fromkeys(split, overfit_subset(rows, args.overfit))
    dtw = dict(gamma=args.gamma, prior=args.position_prior)
    latest = args.output / "checkpoint_latest.pt"
    if latest.exists() and not args.resume:
        raise FileExistsError(f"{latest} exists; pass --resume or choose another --output")
    encoder, targets = build_encoder(config), FrozenBPETargets.load(TEXT)
    model = PositionModel(encoder, targets).to(device)
    torch.manual_seed(config.seed)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    start, best, history = 1, math.inf, []
    if latest.exists():
        _, _, saved = load_checkpoint(latest)
        if SpatialBPEConfig(**saved["config"]) != replace(config, epochs=saved["config"]["epochs"]):
            raise ValueError("Resume configuration differs from the checkpoint")
        encoder.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start, best, history = saved["epoch"] + 1, saved["best"], saved["history"]
    if distributed:
        model = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    data = {k: Lines(args.data, args.features, v, config.input_mode) for k, v in split.items()}
    train, sampler = loader_for(data["train"], config, True, distributed, rank, world)
    val, _ = loader_for(data["val"], config, False, distributed, rank, world)
    split_file = args.output / "synthetic_split.json"
    probe = None
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        split_file.write_text(json.dumps({k: [r["uid"] for r in v] for k, v in split.items()}))
        setup = dict(experiment=args.experiment, objective=args.objective, dtw=dtw if args.objective == "dtw" else None,
                     holdout_font=args.holdout_font, config=asdict(config), parameters=parameter_counts(encoder),
                     device=str(device), world=world, batch_per_process=config.batch_size,
                     images={k: len(v) for k, v in split.items()})
        (args.output / "config.json").write_text(json.dumps(setup, indent=2))
        print(json.dumps(setup), flush=True)
        probe = next(iter(DataLoader(Subset(data["val"], range(min(8, len(data["val"])))), batch_size=8)))

    def record(row):
        history.append(row)
        if rank == 0:
            print(json.dumps(row), flush=True)
            with (args.output / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")

    if start == 1:
        record(dict(epoch=0, val=run_epoch(model, val, device, config, args.objective, dtw, None,
                                           args.max_batches, distributed)))
    for epoch in range(start, config.epochs + 1):
        if sampler:
            sampler.set_epoch(epoch)
        began = time.monotonic()
        row = dict(epoch=epoch, learning_rate=optimizer.param_groups[0]["lr"],
                   train=run_epoch(model, train, device, config, args.objective, dtw, optimizer,
                                   args.max_batches, distributed),
                   val=run_epoch(model, val, device, config, args.objective, dtw, None,
                                 args.max_batches, distributed))
        if rank == 0:
            encoder.eval()
            row["channels"] = channel_statistics(encoder, probe, device)
        row["seconds"] = round(time.monotonic() - began, 1)
        record(row)
        if rank == 0:
            improved = row["val"]["loss"] < best
            best = min(best, row["val"]["loss"])
            for name in ["checkpoint_latest.pt"] + ["checkpoint_best.pt"] * improved:
                save_checkpoint(args.output / name, encoder, targets, optimizer, epoch, best, history, split_file)
        if distributed:
            best_value = torch.tensor(best if rank == 0 else 0.0, dtype=torch.float64, device=device)
            dist.broadcast(best_value, 0)
            best = float(best_value)
    if distributed:
        dist.destroy_process_group()
    return history


if __name__ == "__main__":
    main()
