"""Draw stored ground truth for inspection. Reads files only; fonts are used just for Arabic captions.

    python -m scripts.synthetic_ground_truth.visualize --per-font 10 --workers 6

Every x axis is the image's own x axis, so tokens run from right to left in every panel.
"""

import argparse
import html
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .labels import AMBIGUOUS, DATA, GRID, ROOT, H, W

CAPTION_FONT = "NotoNaskhArabic-Regular.ttf"
RED = (0.84, 0.0, 0.0)  # ambiguous everywhere; no token uses it


def colors(n):
    """Neighbouring occurrences are far apart in hue; reds are skipped."""
    import colorsys

    return [colorsys.hsv_to_rgb(0.07 + 0.84 * ((i * 0.38197) % 1), 0.85, (0.88, 0.62)[i % 2]) for i in range(n)]


def init(font_dir):
    global caption
    import matplotlib

    matplotlib.use("Agg")
    from .render import Renderer

    caption = Renderer(Path(font_dir) / CAPTION_FONT, 96)


def arabic(text):
    """Shaped right-to-left caption as an RGBA image, so no plotting library reorders the text."""
    ink, _ = caption.compose(text)
    return np.pad(ink, 6)


def tint(ink, color):
    return np.dstack([np.full(ink.shape, c) for c in color] + [ink.astype(float)])


def draw(job):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    root, r, tags = job
    uid, n = r["uid"], len(r["ids"])
    gray = np.array(Image.open(root / "images" / f"{uid}.png"))
    mask = np.array(Image.open(root / "masks" / f"{uid}.png"))
    with np.load(root / "targets" / f"{uid}.npz") as file:
        # Stored rows run in reading order; flip them back to physical x for drawing.
        column, window = file["column_occ"][::-1], file["window_occ"][::-1]
        valid = file["column_valid"][::-1]
    palette = colors(n)
    names = ["transcript", "tokens", "image", "boxes", "ownership", "windows", "window_gt", "position_gt", "status", "heatmap"]
    fig, axes = plt.subplots(len(names), 1, figsize=(17, 17.5), layout="constrained",
                             height_ratios=[.8, 1, 1.9, 1.9, 1.9, 1.7, 1.2, 1.2, .35, 4])
    ax = dict(zip(names, axes))
    fig.suptitle(f"{uid}   {r['font_name']}   {r['source']} ({r['split']})   spacing: {r['spacing']}, "
                 f"{r['spacing_edits']} edits   {', '.join(tags)}", fontsize=11)

    def panel(name, title):
        ax[name].set_title(title, fontsize=9, loc="left", pad=2)
        if name not in ("transcript", "tokens"):
            ax[name].set_xlim(0, W)
        ax[name].set_yticks([])
        ax[name].set_xticks([])

    picture = arabic(r["text"])
    ax["transcript"].imshow(tint(picture, (0, 0, 0)))
    panel("transcript", "1. transcript")
    ax["transcript"].axis("off")

    panel("tokens", "3. BPE tokens in reading order, right to left: occurrence number and token id below")
    ax["tokens"].set_xlim(0, n), ax["tokens"].set_ylim(0, 1), ax["tokens"].axis("off")
    scale = (axes[1].figure.get_figwidth() / n) / 0.95  # cell aspect
    for k, token in enumerate(r["tokens"]):
        ink = arabic(token)
        x = n - 1 - k
        height = min(.62, .9 * scale * ink.shape[0] / ink.shape[1])
        width = height * ink.shape[1] / ink.shape[0] / scale
        ax["tokens"].imshow(tint(ink, palette[k]), extent=(x + .5 - width / 2, x + .5 + width / 2, .36, .36 + height), aspect="auto")
        ax["tokens"].text(x + .5, .02, f"{k + 1}\n{r['ids'][k]}", ha="center", va="bottom", fontsize=7, color=palette[k])
    ax["tokens"].set_xlim(0, n), ax["tokens"].set_ylim(0, 1)

    for name in ("image", "boxes", "windows"):
        ax[name].imshow(gray, cmap="gray", vmin=0, vmax=255, extent=(0, W, H, 0), aspect="auto")
    panel("image", "2. synthetic image")
    panel("boxes", "4. token boxes with occurrence numbers")
    for k, (x0, y0, x1, y1) in enumerate(r["boxes"]):
        ax["boxes"].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=palette[k], linewidth=1.4))
        ax["boxes"].text((x0 + x1) / 2, y0 - 1, str(k + 1), color=palette[k], fontsize=8, ha="center", va="bottom", weight="bold")
    ax["boxes"].set_ylim(H, -10)

    canvas = np.ones((H, W, 3))
    for k in range(n):
        canvas[mask == k + 1] = palette[k]
    canvas[mask == AMBIGUOUS] = RED
    canvas = 1 - (1 - canvas) * ((255 - gray) / 255)[..., None] ** .5
    ax["ownership"].imshow(canvas, extent=(0, W, H, 0), aspect="auto", interpolation="nearest")
    panel("ownership", "5, 10. pixel ownership (red = ambiguous, ignored)")

    panel("windows", f"6. the {len(GRID.starts)} sliding windows, 32 pixels wide, stride 16; colour = token with the most ink")
    ax["windows"].set_ylim(H + 46, 0)
    for i, start in enumerate(GRID.starts):
        color = palette[window[i].argmax()] if window[i].any() else (.85, .85, .85)
        ax["windows"].add_patch(Rectangle((start + 1, H + 3 + 22 * (i % 2)), 30, 18, facecolor=color, edgecolor="black", linewidth=.5))
        ax["windows"].text(start + 16, H + 12 + 22 * (i % 2), str(i), fontsize=6, ha="center", va="center", color="white")

    for name, share, extent in (("window_gt", window, (8, W - 8, 0, 1)), ("position_gt", column, (0, W, 0, 1))):
        # Stacked shares as one raster: 100 levels, first token at the bottom.
        level = (np.arange(100, 0, -1) - .5)[:, None] / 100
        top = share.cumsum(1)
        index = (level[..., None] > top[None]).sum(-1)
        picture = np.vstack([palette, np.ones((1, 3))])[np.where(share.any(1), np.minimum(index, n - 1), n)]
        ax[name].imshow(picture, extent=extent, aspect="auto", interpolation="nearest")
    panel("window_gt", "7. window targets (stacked shares; each bar spans one stride)")
    panel("position_gt", f"8. feature-position targets ({GRID.length} positions, 2 pixels each)")

    blank = ~(gray < 255).reshape(H, GRID.length, 2).any((0, 2))
    status = np.where(valid, 0, np.where(blank, 1, 2))
    lookup = np.array([(.25, .6, .35), (.9, .9, .9), RED])
    ax["status"].imshow(lookup[status][None], extent=(0, W, 0, 1), aspect="auto", interpolation="nearest")
    panel("status", f"10. green: supervised ({valid.sum()}), grey: blank ({blank.sum()}), red: only ambiguous ink ({(status == 2).sum()})")

    ax["heatmap"].imshow(column.T, cmap="magma", vmin=0, vmax=1, extent=(0, W, n + .5, .5), aspect="auto", interpolation="nearest")
    panel("heatmap", "9. soft-target heatmap: token occurrence (row) by position; the path runs from top right to bottom left")
    ax["heatmap"].set_yticks(range(1, n + 1), [f"{k + 1}  id {i}" for k, i in enumerate(r["ids"])], fontsize=6)
    ax["heatmap"].set_xticks(range(0, W + 1, 128))
    fig.savefig(root / "visualizations" / f"{uid}.png", dpi=95)
    plt.close(fig)
    return uid


def categories(r):
    words = [len(w) for w in r["text"].split()]
    return [name for name, ok in {
        "ligature across tokens": any(g[3] == AMBIGUOUS for g in r["glyphs"]),
        "ligature inside a token": any(g[2] - g[1] > 1 and g[3] != AMBIGUOUS for g in r["glyphs"]),
        "repeated token": len(set(r["ids"])) < len(r["ids"]),
        "long word": max(words) >= 9,
        "short words": sum(w <= 2 for w in words) >= 3}.items() if ok]


def contact_sheet(root, rows, path):
    from PIL import ImageDraw

    sheet = Image.new("L", (W + 16, 146 * len(rows)), 255)
    pen = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        pen.text((8, 146 * i + 2), f"{r['uid']}  {r['font_name']}  {r['source']}", fill=90)
        sheet.paste(Image.open(root / "images" / f"{r['uid']}.png"), (8, 146 * i + 15))
    sheet.save(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--font-dir", type=Path, default=ROOT / "DataSet/synthetic_fonts")
    p.add_argument("--per-font", type=int, default=10)
    p.add_argument("--per-category", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    rows = [json.loads(line) for line in (args.data / "manifest.jsonl").read_text(encoding="utf8").splitlines()]
    rng, chosen, by_font = random.Random(args.seed), {}, defaultdict(list)
    for r in rows:
        by_font[r["font_name"]].append(r)
    folder = args.data / "visualizations"
    folder.mkdir(exist_ok=True)
    for name, group in sorted(by_font.items()):
        sample = rng.sample(group, min(args.per_font, len(group)))
        books = {r["book"] for r in sample}
        for book in sorted({r["book"] for r in group} - books):  # every book in every font
            sample.append(rng.choice([r for r in group if r["book"] == book]))
        contact_sheet(args.data, sample, folder / f"contact_{Path(name).stem}.png")
        for r in sample:
            chosen.setdefault(r["uid"], (r, ["random"]))
    for category in ("ligature across tokens", "ligature inside a token", "repeated token", "long word", "short words"):
        group = [r for r in rows if category in categories(r) and r["uid"] not in chosen]
        for r in rng.sample(group, min(args.per_category, len(group))):
            chosen[r["uid"]] = (r, [f"chosen for: {category}"])
    jobs = [(args.data, r, why + categories(r)) for r, why in chosen.values()]
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.font_dir,)) as pool:
        done = list(pool.map(draw, jobs))
    parts = ["<!doctype html><meta charset=utf-8><title>Synthetic ground truth</title>"
             "<style>body{font:14px sans-serif;margin:2em}img{max-width:100%;border:1px solid #ccc}</style>"
             "<h1>Synthetic ground truth: inspection sheets</h1>"]
    parts += [f"<h2>{html.escape(f.stem)}</h2><img src='{f.name}'>" for f in sorted(folder.glob("contact_*.png"))]
    for _, r, tags in jobs:
        parts.append(f"<h2>{r['uid']} · {html.escape(r['font_name'])} · {html.escape(r['source'])}</h2>"
                     f"<p dir=rtl lang=ar style='font-size:22px'>{html.escape(r['text'])}</p>"
                     f"<p>{html.escape(', '.join(tags))}</p><img loading=lazy src='{r['uid']}.png'>")
    (folder / "index.html").write_text("\n".join(parts), encoding="utf8")
    print(f"{len(done)} examples in {folder}/index.html")


if __name__ == "__main__":
    main()
