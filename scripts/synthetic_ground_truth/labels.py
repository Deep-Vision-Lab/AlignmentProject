"""Shared coordinate contract. No font or shaping dependencies."""

import hashlib
import json
from pathlib import Path

import numpy as np

from spatial_bpe.config import experiment
from spatial_bpe.geometry import feature_geometry

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "DataSet" / "synthetic_ground_truth"
TEXT = ROOT / "configs" / "spatial_bpe"
CONFIG = experiment("E0")
GRID = feature_geometry(CONFIG)
W, H = CONFIG.image_width, CONFIG.image_height
AMBIGUOUS = 255  # mask value; 0 is paper and 1..L are token occurrences in reading order
FORMAT = "spatial_e0_v2"
SPLITS = ("train", "val")


def fingerprint():
    h = hashlib.sha256()
    for name in ("tokenizer.json", "codebook.npy", "metadata.json"):
        h.update((TEXT / name).read_bytes())
    return h.hexdigest()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def ground_truth(gray, owner, rows):
    """Soft targets from inked pixels: P(i,k) = ink of token k in i / reliably assigned ink in i.

    Returns reading-order rows (index 0 is the RIGHT end of the line) for the 512 feature
    positions ("column") and the 63 sliding windows ("window"): mass, share per token
    occurrence, share per codebook row, and whether the position is supervised.
    """
    n = len(rows)
    y, x = np.nonzero((owner > 0) & (owner <= n))
    ids = owner[y, x].astype(np.int32) - 1
    by_x = np.bincount(x * n + ids, weights=255 - gray[y, x], minlength=W * n).reshape(W, n)
    masses = by_x.reshape(GRID.length, GRID.stride, n).sum(1)
    windows = masses[GRID.index.numpy()].sum(1)
    result = {}
    for name, raw in [("column", masses), ("window", windows)]:
        a = (raw[::-1] if CONFIG.rtl else raw).astype(np.float32)
        s = a.sum(1)
        result[name + "_mass"] = s
        result[name + "_occ"] = a / np.maximum(s[:, None], 1)
        dst = np.zeros((len(s), 126), np.float32)
        for i, r in enumerate(rows):
            dst[:, r] += result[name + "_occ"][:, i]
        result[name + "_vocab"] = dst
        result[name + "_valid"] = s > 0
    return result
