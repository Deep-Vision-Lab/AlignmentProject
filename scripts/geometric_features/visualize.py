"""Inspection report: at least 30 lines over all fonts, plus enlarged letters.

    python -m scripts.geometric_features.visualize

Writes <output>/lines/*.png (image, eight maps, overlay, sliding windows with BPE ground truth),
<output>/letters.png and index.html.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts.synthetic_ground_truth.labels import DATA, GRID, ROOT
from scripts.synthetic_ground_truth.train import verified_rows

from .features import CHANNELS, SIGNED, dequantize
from .generate import OUTPUT as FEATURES

LETTERS = "بتثنيجحخسشصضعغ"


def overlay(gray, maps):
    color = np.repeat(gray[..., None], 3, -1).copy()
    color[maps[7] > 0.5] = (255, 165, 0)
    color[maps[0] > 0.5] = (255, 0, 0)
    color[maps[5] > 0.6] = (0, 160, 0)
    color[maps[6] > 0.6] = (0, 0, 255)
    return color


def load(data, features, uid):
    with Image.open(data / "images" / f"{uid}.png") as image:
        gray = np.array(image.convert("L"))
    with np.load(features / "features" / f"{uid}.npz") as file:
        return gray, dequantize(file["geometry"])


def sheet(path, data, features, row):
    gray, maps = load(data, features, row["uid"])
    with np.load(data / "targets" / f"{row['uid']}.npz") as t:
        occ = t["window_occ"]  # [63, tokens] in reading order (window 0 is the right end)
    fig, axes = plt.subplots(11, 1, figsize=(16, 26), gridspec_kw=dict(height_ratios=[1] * 10 + [3]))
    axes[0].imshow(gray, cmap="gray"), axes[0].set_title(f"{row['uid']}  {row['font_name']}: grayscale")
    for c, name in enumerate(CHANNELS):
        signed = c in SIGNED
        axes[c + 1].imshow(maps[c], cmap="RdBu" if signed else "magma", vmin=-1 if signed else 0, vmax=1)
        axes[c + 1].set_title(f"channel {c + 1}: {name}")
    axes[9].imshow(overlay(gray, maps))
    axes[9].set_title("overlay: skeleton red, endpoints green, junctions blue, small components orange; "
                      "lines: window starts")
    for x in GRID.starts:
        axes[9].axvline(x, color="gray", lw=0.4, alpha=0.6)
    # Physical order, so the matrix lines up with the images above (right-to-left text).
    physical = occ[::-1].T
    axes[10].imshow(physical, aspect="auto", extent=(0, 1024, len(physical) - 0.5, -0.5), cmap="viridis")
    axes[10].set_yticks(range(len(physical)), row["tokens"], fontsize=6)
    axes[10].set_title("BPE ground truth per sliding window [token, window], drawn at the window's position")
    fig.tight_layout()
    fig.savefig(path, dpi=75)
    plt.close(fig)


def letters(path, data, features, rows):
    """For every font and letter, one crop around a glyph whose only character is that letter."""
    found = {}
    for row in rows:
        for glyph, start, stop, _, x0, y0, x1, y1, *_ in row["glyphs"]:
            key = (row["font"], row["text"][start:stop])
            if stop - start == 1 and key[1] in LETTERS and key not in found and x1 - x0 >= 6:
                found[key] = (row, (x0, y0, x1, y1))
        if len(found) >= 5 * len(LETTERS):
            break
    fig, axes = plt.subplots(10, len(LETTERS), figsize=(2 * len(LETTERS), 26))
    for ax in axes.ravel():
        ax.axis("off")
    for (font, letter), (row, (x0, y0, x1, y1)) in found.items():
        gray, maps = load(data, features, row["uid"])
        cx = (x0 + x1) // 2
        a = max(0, cx - max(24, (x1 - x0) // 2 + 6))
        b = min(1024, cx + max(24, (x1 - x0) // 2 + 6))
        column = LETTERS.index(letter)
        axes[2 * font, column].imshow(gray[:, a:b], cmap="gray", interpolation="nearest")
        axes[2 * font + 1, column].imshow(overlay(gray, maps)[:, a:b], interpolation="nearest")
        axes[2 * font, column].set_title(f"U+{ord(letter):04X} {letter} font {font}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return len(found)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--features", type=Path, default=FEATURES)
    p.add_argument("--output", type=Path, default=ROOT / "Results" / "geometric_features" / "visualizations")
    p.add_argument("--per-font", type=int, default=7)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    rows = verified_rows(args.data)
    rng = np.random.default_rng(args.seed)
    (args.output / "lines").mkdir(parents=True, exist_ok=True)
    pages = []
    for font in sorted({r["font"] for r in rows}):
        group = [r for r in rows if r["font"] == font]
        for i in rng.choice(len(group), min(args.per_font, len(group)), replace=False):
            path = args.output / "lines" / f"{group[i]['uid']}.png"
            sheet(path, args.data, args.features, group[i])
            pages.append(path.name)
    count = letters(args.output / "letters.png", args.data, args.features, rows)
    html = "".join(f'<h3>{n}</h3><img src="lines/{n}" style="max-width:100%">' for n in pages)
    (args.output / "index.html").write_text(
        f'<meta charset="utf-8"><h2>Letters</h2><img src="letters.png" style="max-width:100%"><h2>Lines</h2>{html}')
    print(json.dumps(dict(lines=len(pages), letter_crops=count, output=str(args.output))))


if __name__ == "__main__":
    main()
