"""Train E0 with soft cross entropy on previously verified files. No renderer is imported."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from spatial_bpe.encoder import SpatialEncoder
from spatial_bpe.images import MEAN, STD
from spatial_bpe.segments import segment_embeddings
from spatial_bpe.text import FrozenBPETargets
from spatial_bpe.train import save_checkpoint

from .labels import CONFIG, DATA, TEXT, fingerprint


def verified_rows(root):
    meta = json.loads((root / "dataset.json").read_text())
    qa = json.loads((root / "qa_report.json").read_text())
    data = (root / "manifest.jsonl").read_bytes()
    if (
        meta["format"] != "spatial_e0_v1"
        or meta["text_sha256"] != fingerprint()
        or qa["status"] != "passed"
        or qa["examples"] != meta["count"]
        or qa["manifest_sha256"] != hashlib.sha256(data).hexdigest()
    ):
        raise ValueError("Dataset, verification report or tokenizer mismatch")
    return [json.loads(line) for line in data.splitlines()]


def validation(row):
    # Keep all fonts and spacing variants of an identical line on the same side.
    key = row["text"].replace(" ", "").encode()
    return int(hashlib.sha256(key).hexdigest(), 16) % 20 == 0


class SavedLines(Dataset):
    def __init__(self, root, rows):
        self.root = root
        self.uids = [r["uid"] for r in rows]

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, idx):
        uid = self.uids[idx]
        with Image.open(self.root / "images" / (uid + ".png")) as im:
            pixels = torch.from_numpy(np.array(im, dtype=np.float32))[None]
        with np.load(self.root / "targets" / (uid + ".npz"), allow_pickle=False) as target:
            y = torch.from_numpy(target["column_vocab"])
        return (pixels / 255.0 - MEAN) / STD, y


def line_ce(logits, y):
    valid = y.sum(-1) > 0
    n = valid.sum(1)
    if (n == 0).any():
        raise ValueError("No reliable labels for a line")
    ce = F.cross_entropy(logits.transpose(1, 2), y.transpose(1, 2), reduction="none")
    return (ce * valid).sum(1) / n


def epoch(encoder, book, loader, device, optimizer=None, limit=0):
    training = optimizer is not None
    encoder.train(training)
    amp = device.type == "cuda" and CONFIG.use_amp and torch.cuda.is_bf16_supported()
    total = count = 0
    for images, y in loader:
        images, y = images.to(device), y.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16):
                features = encoder(images)
            # Use the existing segment projection at duration one, in reading order.
            z, _ = segment_embeddings(features, encoder.projection, 1, 1)
            logits = z.squeeze(2) @ book.codebook.T / CONFIG.temperature
            losses = line_ce(logits, y)
            if not torch.isfinite(losses).all():
                raise FloatingPointError("Nonfinite CE")
            if training:
                losses.mean().backward()
                torch.nn.utils.clip_grad_norm_(
                    encoder.parameters(), CONFIG.grad_clip, error_if_nonfinite=True
                )
                optimizer.step()
        total += losses.detach().sum().item()
        count += len(images)
        if limit and count >= limit * loader.batch_size:
            break
    return {"loss": total / count, "lines": count}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=CONFIG.epochs)
    p.add_argument("--batch-size", type=int, default=CONFIG.batch_size)
    p.add_argument("--workers", type=int, default=CONFIG.num_workers)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-batches", type=int, default=0, help="Limit each pass for a smoke test")
    args = p.parse_args()
    torch.manual_seed(CONFIG.seed)
    device = torch.device(args.device)
    rows = verified_rows(args.data)
    train, val = [[r for r in rows if validation(r) == flag] for flag in (False, True)]
    if not train or not val:
        raise ValueError("Need enough distinct texts for both training and validation")
    args.output.mkdir(exist_ok=False, parents=True)
    encoder = SpatialEncoder(CONFIG).to(device)
    book = FrozenBPETargets.load(TEXT).to(device)
    optimizer = torch.optim.AdamW(
        encoder.parameters(), lr=CONFIG.learning_rate, weight_decay=CONFIG.weight_decay
    )
    loaders = [
        DataLoader(
            SavedLines(args.data, group),
            batch_size=args.batch_size,
            shuffle=(i == 0),
            num_workers=args.workers,
        )
        for i, group in enumerate([train, val])
    ]
    split = {"train": [r["uid"] for r in train], "val": [r["uid"] for r in val]}
    split_file = args.output / "synthetic_split.json"
    split_file.write_text(json.dumps(split))
    history, best = [], float("inf")
    print(f"{len(train)} training and {len(val)} validation examples")
    for step in range(1, args.epochs + 1):
        row = {
            "epoch": step,
            "train": epoch(encoder, book, loaders[0], device, optimizer, args.max_batches),
            "val": epoch(encoder, book, loaders[1], device, None, args.max_batches),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        improved = row["val"]["loss"] < best
        best = min(best, row["val"]["loss"])
        for name in ["checkpoint_latest.pt"] + ["checkpoint_best.pt"] * improved:
            save_checkpoint(args.output / name, encoder, book, optimizer, step, best, history, split_file)


if __name__ == "__main__":
    main()
