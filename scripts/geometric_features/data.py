"""Stored inputs and token targets of the synthetic lines. Nothing geometrical is computed here."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from spatial_bpe.images import MEAN, STD

from .features import dequantize

MAX_TOKENS = 128


def verified_features(root, data):
    """The feature build must have passed verification against this exact source manifest."""
    root = Path(root)
    report = root / "qa_report.json"
    qa = json.loads(report.read_text()) if report.is_file() else {"status": "missing"}
    source = hashlib.sha256((Path(data) / "manifest.jsonl").read_bytes()).hexdigest()
    if qa["status"] != "passed" or qa["source_manifest_sha256"] != source:
        raise ValueError("The geometrical features have not passed verification for this dataset")


class Lines(Dataset):
    def __init__(self, data, features, rows, input_mode):
        self.data, self.features, self.rows, self.input_mode = Path(data), Path(features), list(rows), input_mode

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        uid = row["uid"]
        if self.input_mode == "grayscale":
            with Image.open(self.data / "images" / f"{uid}.png") as im:
                pixels = torch.from_numpy(np.array(im, dtype=np.float32))[None]
            image = (pixels / 255.0 - MEAN) / STD
        else:
            with np.load(self.features / "features" / f"{uid}.npz") as file:
                image = torch.from_numpy(dequantize(file["geometry"]))
        n = len(row["rows"])
        if n > MAX_TOKENS:
            raise ValueError(f"{uid} has {n} tokens")
        with np.load(self.data / "targets" / f"{uid}.npz") as t:
            item = {k: torch.from_numpy(t[k]) for k in
                    ("column_vocab", "column_valid", "column_mass", "window_vocab", "window_valid")}
            item["column_occ"] = torch.zeros(len(t["column_occ"]), MAX_TOKENS)
            item["column_occ"][:, :n] = torch.from_numpy(t["column_occ"])
            item["window_tokens"] = torch.from_numpy((t["window_occ"] > 0).sum(1))
        ids, letters, repeated = (torch.zeros(MAX_TOKENS, dtype=torch.long) for _ in range(3))
        ids[:n] = torch.tensor(row["rows"])
        letters[:n] = torch.tensor([len(x) for x in row["tokens"]])
        repeated[:n] = torch.tensor([int(row["rows"].count(r) > 1) for r in row["rows"]])
        item.update(image=image, rows=ids, letters=letters, repeated=repeated,
                    tokens=torch.tensor(n), font=torch.tensor(row["font"]))
        return item
