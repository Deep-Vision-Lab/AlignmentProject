"""Train the unchanged E0 encoder with soft-target cross entropy on verified files.

    python -m scripts.synthetic_ground_truth.train --output Weights/synthetic_e0
    torchrun --standalone --nproc_per_node=2 -m scripts.synthetic_ground_truth.train --output ...

For feature position i with contextual feature h_i and frozen codebook rows e_k:

    z_i = normalize(projection(h_i)),   logits(i,k) = z_i . e_k / temperature
    L = -1/N sum_i sum_k Y(i,k) log softmax(logits(i,:))_k     over the N supervised positions

No renderer, font, DTW or segment search is imported here.
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler

from spatial_bpe.config import SpatialBPEConfig
from spatial_bpe.diagnostics import variance_statistics
from spatial_bpe.encoder import SpatialEncoder, parameter_counts
from spatial_bpe.images import MEAN, STD
from spatial_bpe.segments import full_precision
from spatial_bpe.text import FrozenBPETargets
from spatial_bpe.train import load_checkpoint, save_checkpoint

from .labels import CONFIG, DATA, FORMAT, TEXT, fingerprint

# Everything else would change the architecture or no longer fit the stored targets.
TUNABLE = ("batch_size", "epochs", "learning_rate", "weight_decay", "grad_clip", "temperature", "use_amp",
           "num_workers", "seed")


def verified_rows(root):
    meta = json.loads((root / "dataset.json").read_text(encoding="utf8"))
    report = root / "qa_report.json"
    qa = json.loads(report.read_text(encoding="utf8")) if report.is_file() else {"status": "missing"}
    data = (root / "manifest.jsonl").read_bytes()
    if meta["format"] != FORMAT or meta["text_sha256"] != fingerprint():
        raise ValueError("Dataset format or tokenizer does not match this code")
    if qa["status"] != "passed" or qa["manifest_sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError("This dataset has not passed verification; run verify first")
    return [json.loads(line) for line in data.splitlines()]


class SavedLines(Dataset):
    """Stored PNG and NPZ only. Targets are in reading order, like the encoder's output."""

    def __init__(self, root, rows):
        self.root, self.uids = Path(root), [r["uid"] for r in rows]

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, index):
        uid = self.uids[index]
        with Image.open(self.root / "images" / f"{uid}.png") as im:
            pixels = torch.from_numpy(np.array(im, dtype=np.float32))[None]
        with np.load(self.root / "targets" / f"{uid}.npz", allow_pickle=False) as target:
            y, valid = torch.from_numpy(target["column_vocab"]), torch.from_numpy(target["column_valid"])
        return (pixels / 255.0 - MEAN) / STD, y, valid


class PositionModel(nn.Module):
    """Encoder and its existing projection in one forward, so DDP sees every parameter."""

    def __init__(self, encoder, targets):
        super().__init__()
        self.encoder, self.targets = encoder, targets

    def forward(self, images):
        """Cosines [B,T,126] to the frozen codebook, and the unit embeddings [B,T,128]."""
        features, projection = self.encoder(images), self.encoder.projection
        with full_precision(images.device.type):
            z = F.normalize(F.linear(features.float(), projection.weight.float(), projection.bias.float()), dim=-1)
            return z @ self.targets.codebook.T, z


def soft_cross_entropy(cosine, y, valid, temperature):
    """Sum over supervised positions and their number N; the caller divides."""
    log_p = F.log_softmax(cosine[valid] / temperature, dim=-1)
    return -(y[valid] * log_p).sum(), int(valid.sum())


@torch.no_grad()
def position_statistics(cosine, y, valid, temperature):
    """Sums over supervised positions; divide by the last entry."""
    c, y = cosine[valid], y[valid]
    present = y > 0
    correct = (c * y).sum(1)
    wrong = c.masked_fill(present, 0).sum(1) / (~present).sum(1)
    hardest = c.masked_fill(present, -2).max(1).values
    hit = c.argmax(1) == y.argmax(1)
    error = (y - (c / temperature).softmax(1)).abs().sum(1) / 2
    return torch.stack([hit.sum(), correct.sum(), wrong.sum(), hardest.sum(), error.sum(),
                        torch.tensor(float(len(c)), device=c.device)]).cpu().double()


NAMES = ("accuracy", "correct_cosine", "wrong_cosine", "hardest_wrong_cosine", "assignment_error")


def collapse_statistics(z, labels):
    """Similarity of embeddings of different tokens against the same token; 1 and 1 means collapse."""
    similarity = z @ z.T
    same = labels[:, None] == labels[None]
    off = ~torch.eye(len(z), dtype=torch.bool)
    return dict(same_token_similarity=float(similarity[same & off].mean()),
                different_token_similarity=float(similarity[~same].mean()),
                effective_rank=variance_statistics(z)["effective_rank"])


def reduce_sum(values, device, distributed):
    values = values.to(device)
    if distributed:
        dist.all_reduce(values)
    return values.cpu()


def run_epoch(model, loader, device, config, optimizer=None, max_batches=0, distributed=False):
    training = optimizer is not None
    model.train(training)
    amp = config.use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.float32 if device.type == "mps" else torch.float64
    loss_sum, statistics, kept, norms = 0.0, torch.zeros(len(NAMES) + 1, dtype=torch.float64), [], []
    for number, (images, y, valid) in enumerate(loader):
        if max_batches and number >= max_batches:
            break
        images, y, valid = (t.to(device, non_blocking=True) for t in (images, y, valid))
        with torch.set_grad_enabled(training), torch.autocast(
                "cuda" if amp else "cpu", dtype=torch.bfloat16, enabled=amp):
            cosine, z = model(images)
        with torch.set_grad_enabled(training):
            total, used = soft_cross_entropy(cosine, y, valid, config.temperature)
        if training:
            count = torch.tensor(float(used), dtype=dtype)
            everyone = max(1.0, float(reduce_sum(count, device, distributed)))
            # DDP averages gradients over ranks; this makes the result the mean over all N positions.
            objective = total * (dist.get_world_size() if distributed else 1) / everyone
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            norms.append(float(norm))
        loss_sum += float(total.detach())
        statistics += position_statistics(cosine.detach(), y, valid, config.temperature)
        if len(kept) < 8:  # a fixed-size sample of positions is enough for the similarity matrix
            pick = torch.nonzero(valid.flatten()).flatten()
            pick = pick[torch.linspace(0, len(pick) - 1, min(256, len(pick)), device=pick.device).long()]
            kept.append((z.detach().flatten(0, 1)[pick].cpu(), y.flatten(0, 1)[pick].argmax(1).cpu()))
    summed = reduce_sum(torch.cat((torch.tensor([loss_sum], dtype=torch.float64), statistics)).to(dtype), device, distributed)
    positions = max(1.0, float(summed[-1]))
    row = dict(loss=float(summed[0]) / positions, **{k: float(v) / positions for k, v in zip(NAMES, summed[1:-1])},
               positions=int(positions), **collapse_statistics(*map(torch.cat, zip(*kept))))
    if not math.isfinite(row["loss"]):
        raise FloatingPointError("Nonfinite loss")
    return dict(row, grad_norm=float(np.mean(norms))) if training else row


def reference_values(dataset, limit=400):
    """Loss and accuracy of ignoring the image, and the lowest loss soft targets and T allow."""
    counts, floor, total = 0.0, 0.0, 0
    for i in np.linspace(0, len(dataset) - 1, min(limit, len(dataset))).astype(int):
        _, y, valid = dataset[i]
        y = y[valid].double()
        counts = counts + y.sum(0)
        floor += float(-(y * y.clamp_min(1e-12).log()).sum())
        total += len(y)
    share = counts / total
    return dict(uniform_loss=math.log(len(share)), token_frequency_loss=float(-(share * share.clamp_min(1e-12).log()).sum()),
                most_frequent_token_accuracy=float(share.max()), target_entropy=floor / total)


def make_loader(root, rows, config, training, distributed, rank, world):
    data, sampler = SavedLines(root, rows), None
    if distributed and training:
        sampler = DistributedSampler(data, world, rank, shuffle=True, seed=config.seed, drop_last=True)
    elif distributed:  # no repeated lines in validation
        data = Subset(data, range(rank, len(data), world))
    return DataLoader(data, batch_size=config.batch_size, shuffle=training and sampler is None, sampler=sampler,
                      num_workers=config.num_workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=config.num_workers > 0,
                      generator=torch.Generator().manual_seed(config.seed)), sampler


def overfit_subset(rows, count):
    """`count` training images spread evenly over fonts and source lines."""
    rows = sorted((r for r in rows if r["split"] == "train"), key=lambda r: (r["font"], r["uid"]))
    return [rows[i] for i in np.linspace(0, len(rows) - 1, count).astype(int)]


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="continue from checkpoint_latest.pt if present")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-batches", type=int, default=0, help="smoke tests only: limit every pass")
    p.add_argument("--overfit", type=int, default=0, metavar="N", help="train and evaluate on the same N images")
    p.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE", help=f"override any of: {', '.join(TUNABLE)}")
    args = p.parse_args(argv)
    overrides = {}
    for item in args.set:
        name, _, value = item.partition("=")
        if name not in TUNABLE or not value:
            p.error(f"Cannot set {item!r}; the architecture and geometry are fixed. Allowed: {', '.join(TUNABLE)}")
        kind = type(getattr(CONFIG, name))
        overrides[name] = value.lower() in {"1", "true", "yes"} if kind is bool else kind(value)
    return args, replace(CONFIG, **overrides)


def main(argv=None):
    args, config = parse_arguments(argv)
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    distributed = world > 1
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    random.seed(config.seed), np.random.seed(config.seed), torch.manual_seed(config.seed)
    rows = verified_rows(args.data)
    split = {name: [r for r in rows if r["split"] == name] for name in ("train", "val")}
    if args.overfit:
        split = dict.fromkeys(split, overfit_subset(rows, args.overfit))
    if not all(split.values()):
        raise ValueError("The dataset needs both training and validation lines")
    latest = args.output / "checkpoint_latest.pt"
    if latest.exists() and not args.resume:
        raise FileExistsError(f"{latest} exists; pass --resume or choose another --output")
    encoder, targets = SpatialEncoder(config), FrozenBPETargets.load(TEXT)
    model = PositionModel(encoder, targets).to(device)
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
    train, sampler = make_loader(args.data, split["train"], config, True, distributed, rank, world)
    val, _ = make_loader(args.data, split["val"], config, False, distributed, rank, world)
    split_file = args.output / "synthetic_split.json"
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        split_file.write_text(json.dumps({k: [r["uid"] for r in v] for k, v in split.items()}))
        print(json.dumps(dict(references=reference_values(SavedLines(args.data, split["val"])), config=asdict(config),
                              parameters=parameter_counts(encoder), device=str(device), world=world,
                              images={k: len(v) for k, v in split.items()})), flush=True)
    if start == 1:
        before = run_epoch(model, val, device, config, None, args.max_batches, distributed)
        history.append(dict(epoch=0, val=before))
        if rank == 0:
            print(json.dumps(history[-1]), flush=True)
    for epoch in range(start, config.epochs + 1):
        if sampler:
            sampler.set_epoch(epoch)
        began = time.monotonic()
        row = dict(epoch=epoch, train=run_epoch(model, train, device, config, optimizer, args.max_batches, distributed),
                   val=run_epoch(model, val, device, config, None, args.max_batches, distributed))
        row["seconds"] = round(time.monotonic() - began, 1)
        history.append(row)
        if rank == 0:
            print(json.dumps(row), flush=True)
            improved = row["val"]["loss"] < best
            best = min(best, row["val"]["loss"])
            for name in ["checkpoint_latest.pt"] + ["checkpoint_best.pt"] * improved:
                save_checkpoint(args.output / name, encoder, targets, optimizer, epoch, best, history, split_file)
    if distributed:
        dist.destroy_process_group()
    return history


if __name__ == "__main__":
    main()
