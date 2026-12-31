"""Where do positions of one token stop being distinct? Plus figures of one model's internals.

    python -m scripts.geometric_features.diagnose --experiment G2_geometry8_ce

Uses synthetic VALIDATION lines only and the best checkpoint.

local distinctness   mean cosine of two positions of the SAME token occurrence, of two different
                     token ids in the same line, and of positions 1/4 occurrence apart, at three
                     stages: CNN columns (512), Transformer output (512), final embedding (128).
                     "same" near 1 means the positions inside a token became indistinguishable.
font consistency     one source line in different fonts: cosine of the mean embedding of the same
                     occurrence, against different token ids across fonts.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from scripts.synthetic_ground_truth.labels import DATA, ROOT, TEXT
from scripts.synthetic_ground_truth.train import verified_rows
from spatial_bpe.text import FrozenBPETargets
from spatial_bpe.train import load_checkpoint

from .data import Lines
from .dtw_align import viterbi
from .features import CHANNELS, SIGNED
from .generate import OUTPUT as FEATURES
from .train import EXPERIMENTS, WEIGHTS

RESULTS = ROOT / "Results" / "geometric_features"
STAGES = ("cnn", "transformer", "embedding")


@torch.no_grad()
def stages_of(encoder, codebook, image):
    """One line -> (stage vectors [512,D], cosine [512,126], internals)."""
    contextual, s = encoder(image[None], return_stages=True)
    z = F.normalize(encoder.projection(contextual[0].float()), dim=-1)
    vectors = dict(cnn=s["transformer_input"][0].float(), transformer=contextual[0].float(), embedding=z)
    return vectors, z @ codebook.T, s


def distinctness(vectors, occurrence, token, valid):
    """Per stage: sums and counts of cosine for same occurrence / other token / far within occurrence."""
    where = torch.nonzero(valid).flatten()
    occurrence, token = occurrence[where], token[where]
    same = occurrence[:, None] == occurrence[None]
    other = token[:, None] != token[None]
    index = torch.arange(len(where), device=where.device)
    size = same.sum(1)
    far = same & ((where[:, None] - where[None]).abs() >= (size[:, None] // 4).clamp_min(4))
    same &= index[:, None] != index[None]
    result = {}
    for stage, values in vectors.items():
        unit = F.normalize(values[where], dim=-1)
        similarity = unit @ unit.T
        for name, mask in (("same_token", same), ("same_token_far", far), ("different_token", other)):
            result[stage, name] = np.array([float(similarity[mask].sum()), float(mask.sum())])
    return result


def figures(folder, uid, item, encoder, vectors, cosine, internals, text_rows, tokens):
    folder.mkdir(parents=True, exist_ok=True)
    valid = item["column_valid"].numpy()
    where = np.nonzero(valid)[0]
    n = len(text_rows)
    occ = item["column_occ"][:, :n].numpy()
    log_p = (cosine / encoder.config.temperature).log_softmax(-1).double().cpu().numpy()
    probability = np.exp(log_p[:, text_rows])
    predicted = viterbi(-log_p[where][:, text_rows]) if len(where) >= n else None

    image = item["image"].numpy()
    names = CHANNELS if len(image) == 8 else ("grayscale",)
    fig, axes = plt.subplots(len(names), 1, figsize=(18, 1.8 * len(names)), squeeze=False)
    for c, (ax, name) in enumerate(zip(axes[:, 0], names)):
        signed = c in SIGNED and len(names) == 8
        ax.imshow(image[c], cmap="RdBu" if signed else "gray", vmin=-1 if signed else None, vmax=1 if signed else None)
        ax.set_title(f"input: {name}")
    fig.tight_layout(), fig.savefig(folder / f"{uid}_input.png", dpi=80), plt.close(fig)

    # CNN output of the eight learned channels, merged to the full line, physical left to right.
    spatial = internals["spatial"][0].float().cpu().numpy()
    fig, axes = plt.subplots(len(spatial), 1, figsize=(18, 1.6 * len(spatial)))
    for c, ax in enumerate(axes):
        ax.imshow(spatial[c], aspect="auto"), ax.set_title(f"CNN output channel {c}")
    fig.tight_layout(), fig.savefig(folder / f"{uid}_cnn.png", dpi=70), plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(18, 12))
    for ax, stage in zip(axes, STAGES):
        ax.imshow(vectors[stage].cpu().numpy().T, aspect="auto", cmap="RdBu_r")
        ax.set_title(f"{stage} vectors (x: position in reading order, y: dimension)")
    fig.tight_layout(), fig.savefig(folder / f"{uid}_vectors.png", dpi=70), plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(18, 9), sharex=True)
    truth = occ.T.copy()
    axes[0].imshow(truth, aspect="auto", cmap="viridis", vmin=0, vmax=1), axes[0].set_title("ground truth [token, position]")
    axes[1].imshow(probability.T, aspect="auto", cmap="viridis"), axes[1].set_title("predicted probability of each transcript token")
    if predicted is not None:
        for ax in axes:
            ax.plot(where, predicted, "r.", ms=2, label="forced alignment")
        starts = [where[predicted == k][0] for k in range(n) if (predicted == k).any()]
        true_starts = [np.nonzero((occ.argmax(1) == k) & valid)[0] for k in range(n)]
        for x in starts:
            axes[1].axvline(x, color="red", lw=0.5)
        for w in true_starts:
            if len(w):
                axes[1].axvline(w[0], color="white", lw=0.5, ls="--")
        axes[1].legend(loc="upper right")
    for ax in axes:
        ax.set_yticks(range(n), tokens, fontsize=6)
    fig.tight_layout(), fig.savefig(folder / f"{uid}_alignment.png", dpi=80), plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, stage in zip(axes, STAGES):
        unit = F.normalize(vectors[stage][torch.as_tensor(where, device=cosine.device)], dim=-1)
        ax.imshow((unit @ unit.T).cpu().numpy(), vmin=-0.2, vmax=1, cmap="magma")
        ax.set_title(f"{stage}: position-position cosine")
    fig.tight_layout(), fig.savefig(folder / f"{uid}_similarity.png", dpi=80), plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--features", type=Path, default=FEATURES)
    p.add_argument("--lines", type=int, default=100, help="source lines, each in all its fonts")
    p.add_argument("--figures", type=int, default=3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    mode = EXPERIMENTS[args.experiment][0]
    output = args.output or RESULTS / "diagnostics" / args.experiment
    encoder, _, saved = load_checkpoint(args.checkpoint or WEIGHTS / args.experiment / "checkpoint_best.pt",
                                        args.device)
    codebook = FrozenBPETargets.load(TEXT).codebook.to(args.device)
    rows = [r for r in verified_rows(args.data) if r["split"] == "val"]
    by_source = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)
    sources = sorted(by_source)
    sources = [sources[i] for i in np.linspace(0, len(sources) - 1, min(args.lines, len(sources))).astype(int)]
    chosen = [r for s in sources for r in sorted(by_source[s], key=lambda r: r["font"])]
    data = Lines(args.data, args.features, chosen, mode)
    total, fonts, drawn = defaultdict(lambda: np.zeros(2)), defaultdict(dict), 0
    consistency = defaultdict(lambda: np.zeros(2))
    for index, row in enumerate(chosen):
        item = data[index]
        vectors, cosine, internals = stages_of(encoder, codebook, item["image"].to(args.device))
        n = len(row["rows"])
        occ = item["column_occ"][:, :n].to(args.device)
        occurrence = occ.argmax(1)
        token = item["rows"].to(args.device)[occurrence]
        valid = item["column_valid"].to(args.device)
        for key, value in distinctness(vectors, occurrence, token, valid).items():
            total[key] += value
        means = {k: F.normalize(vectors["embedding"][valid & (occurrence == k)].mean(0), dim=0)
                 for k in range(n) if bool((valid & (occurrence == k)).any())}
        for font, other in fonts[row["source"]].items():
            for k, v in means.items():
                for j, w in other.items():
                    name = "same_occurrence" if j == k else "different_token" if row["rows"][j] != row["rows"][k] else None
                    if name:
                        consistency[name] += (float(v @ w), 1)
        fonts[row["source"]][row["font"]] = means
        if drawn < args.figures and row["font"] == drawn % 5:
            figures(output / "figures", row["uid"], item, encoder, vectors, cosine, internals, row["rows"], row["tokens"])
            drawn += 1
    mean = lambda v: round(float(v[0] / v[1]), 4) if v[1] else None
    result = dict(experiment=args.experiment, checkpoint_epoch=saved["epoch"], split="synthetic val",
                  lines=len(chosen),
                  local_distinctness={s: {n: mean(total[s, n]) for n in
                                          ("same_token", "same_token_far", "different_token")} for s in STAGES},
                  cross_font_consistency={k: mean(v) for k, v in consistency.items()})
    output.mkdir(parents=True, exist_ok=True)
    (output / "diagnostics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
