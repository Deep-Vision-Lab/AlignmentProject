"""Image-to-image alignment on real manuscript pairs, with the unchanged matcher.

    python -m scripts.geometric_features.evaluate_real prepare --workers 16     # offline features
    python -m scripts.geometric_features.evaluate_real run                      # all four models

No text, boundaries or fine-tuning. Reference masks are read after each prediction. Two settings
are reported, each applied identically to every model:
  default   the matcher's untuned defaults
  shared    one setting chosen on a fixed subset of VALIDATION pairs by the mean F1 of the four
            zero-shot models; never chosen on test pairs
All pairs are cross-book (different hands and scripts). The data has no same-font pairs.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.synthetic_ground_truth.labels import ROOT
from spatial_bpe.data import DEFAULT_SPLITS, load_pairs, select_pairs
from spatial_bpe.evaluate import encode_line, mask_scores, predicted_masks, truth_columns
from spatial_bpe.images import FILTERS, load_crop, prepare_line
from spatial_bpe.matching import MatchSettings, match_lines
from spatial_bpe.segments import segment_embeddings
from spatial_bpe.train import load_checkpoint

from .features import GeometrySettings, dequantize, extract, quantize
from .generate import atomic_write
from .train import EXPERIMENTS, WEIGHTS

RESULTS = ROOT / "Results" / "geometric_features"
REAL = RESULTS / "real_root" / "ArabicData"
CACHE = RESULTS / "real_features"
CATALOGS = ("A_B", "A_C", "B_C")
METRICS = ("precision", "recall", "f1", "iou", "false_positive_rate")


def feature_path(cache, image):
    return cache / (hashlib.sha256(str(Path(image).resolve()).encode()).hexdigest() + ".npz")


def prepare_one(job):
    image, cache = job
    target = feature_path(cache, image)
    if target.is_file():
        return
    gray = load_crop(image)[0].resize((1024, 128), FILTERS["lanczos"])  # as prepare_line does
    import io
    buffer = io.BytesIO()
    np.savez_compressed(buffer, geometry=quantize(extract(np.array(gray), GeometrySettings())))
    atomic_write(target, buffer.getvalue())


def pairs_of(root, split):
    return [p for catalog in CATALOGS for p in select_pairs(load_pairs(root, DEFAULT_SPLITS, catalog), split)]


@torch.no_grad()
def encode(encoder, image, settings, cache):
    """Like spatial_bpe.evaluate.encode_line; geometry models read the precomputed maps."""
    if encoder.config.input_mode == "grayscale":
        line = encode_line(encoder, image, settings)
    else:
        device = next(encoder.parameters()).device
        _, blank, geometry = prepare_line(image, encoder.config, encoder.geometry.length)
        with np.load(feature_path(cache, image)) as file:
            maps = torch.from_numpy(dequantize(file["geometry"]))
        embeddings, _ = segment_embeddings(encoder(maps[None].to(device)), encoder.projection,
                                           settings.segment_min, settings.segment_max)
        line = dict(embeddings=embeddings[0], blank=encoder.to_reading_order(blank, 0), geometry=geometry)
    return {k: v.cpu() if torch.is_tensor(v) else v for k, v in line.items()}


def evaluate(encoder, pairs, grid, cache, device):
    """[[row per pair] per setting]. Each line is encoded once per pass."""
    lines, results = {}, [[] for _ in grid]
    for pair in pairs:
        sides = []
        for side in pair["sides"]:
            if side["image"] not in lines:
                lines[side["image"]] = encode(encoder, side["image"], grid[0], cache)
            sides.append(lines[side["image"]])
        embeddings = [s["embeddings"].to(device) for s in sides]
        for k, settings in enumerate(grid):
            match = match_lines(*embeddings, *(s["blank"] for s in sides), settings)
            masks = predicted_masks(encoder, match, sides)
            scores, columns = [], []
            for mask, side, line in zip(masks, pair["sides"], sides):
                truth = truth_columns(side["mask"], line["geometry"]["source_size"])
                negative = (~truth).sum()
                scores.append(dict(mask_scores(mask, truth),
                                   false_positive_rate=float((mask & ~truth).sum() / negative) if negative else 0.0))
                columns.append(np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0])))).tolist())
            results[k].append(dict(id=pair["id"], catalog=pair["catalog"], annotation=pair["annotation"],
                                   regions=len(match.regions), predicted_columns=columns,
                                   **{m: float(np.mean([s[m] for s in scores])) for m in METRICS}))
    return results


def summarize(rows):
    def mean(subset):
        return dict(pairs=len(subset), **{m: float(np.mean([r[m] for r in subset])) for m in METRICS},
                    pairs_without_region=sum(r["regions"] == 0 for r in subset)) if subset else dict(pairs=0)

    return dict(overall=mean(rows),
                per_catalog={c: mean([r for r in rows if r["catalog"] == c]) for c in CATALOGS},
                manual_masks_only=mean([r for r in rows if r["annotation"] == "manual"]))


def mark_everything(pairs):
    rows = []
    for pair in pairs:
        scores = []
        for side in pair["sides"]:
            with Image.open(side["mask"]) as image:
                size = image.size
            truth = truth_columns(side["mask"], size)
            scores.append(dict(mask_scores(np.ones(size[0], bool), truth), false_positive_rate=float((~truth).any())))
        rows.append(dict(catalog=pair["catalog"], annotation=pair["annotation"], regions=1,
                         **{m: float(np.mean([s[m] for s in scores])) for m in METRICS}))
    return summarize(rows)


def examples(folder, rows, pairs):
    """Best, median and worst pairs by F1: red = predicted columns, green bar = reference."""
    folder.mkdir(parents=True, exist_ok=True)
    by_id = {p["id"]: p for p in pairs}
    order = sorted(rows, key=lambda r: r["f1"])
    chosen = [("worst", order[0]), ("worst2", order[1]), ("typical", order[len(order) // 2]),
              ("typical2", order[len(order) // 2 - 1]), ("best2", order[-2]), ("best", order[-1])]
    for name, row in chosen:
        panels = []
        for side, edges in zip(by_id[row["id"]]["sides"], row["predicted_columns"]):
            with Image.open(side["image"]) as image:
                color = np.array(image.convert("RGB"), dtype=np.float32)
            for x0, x1 in zip(edges[::2], edges[1::2]):
                color[:, x0:x1] = color[:, x0:x1] * 0.65 + np.array([255, 0, 0]) * 0.35
            truth = truth_columns(side["mask"], (color.shape[1], color.shape[0]))
            bar = np.full((max(4, color.shape[0] // 12), color.shape[1], 3), 255.0)
            bar[:, truth] = (0, 160, 0)
            panel = Image.fromarray(np.concatenate((color, bar)).astype(np.uint8))
            panels.append(panel.resize((1200, max(1, round(panel.height * 1200 / panel.width)))))
        sheet = Image.new("RGB", (1200, sum(p.height for p in panels) + 10), "white")
        y = 0
        for panel in panels:
            sheet.paste(panel, (0, y))
            y += panel.height + 10
        sheet.save(folder / f"{name}_f1_{row['f1']:.2f}_{row['id']}.png")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["prepare", "run"])
    p.add_argument("--root", type=Path, default=REAL)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--output", type=Path, default=RESULTS / "real")
    p.add_argument("--reference", type=Path, help="extra checkpoint trained on real lines (not zero-shot)")
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--tune-pairs", type=int, default=30)
    p.add_argument("--limit", type=int, default=0, help="smoke tests only")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if not (args.root / "alignedPairs").is_dir():
        raise SystemExit(f"Real pairs are missing under {args.root}; see scripts/geometric_features/README.md")
    pairs = {s: pairs_of(args.root, s)[: args.limit or None] for s in args.splits}
    if args.command == "prepare":
        args.cache.mkdir(parents=True, exist_ok=True)
        images = sorted({side["image"] for s in {*args.splits, "val"} for q in pairs_of(args.root, s)
                         for side in q["sides"]})
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(prepare_one, ((i, args.cache) for i in images), chunksize=8))
        print(f"features for {len(images)} real line images in {args.cache}")
        return
    models = {name: args.weights / name / "checkpoint_best.pt" for name in EXPERIMENTS}
    missing = [n for n, path in models.items() if not path.is_file()]
    for name in missing:
        del models[name]
    # Extra DTW runs with another diagonal prior are reported too; they never choose the settings.
    models.update({p.parent.name: p for p in sorted(args.weights.glob("*_prior*/checkpoint_best.pt"))})
    if args.reference and args.reference.is_file():
        models["reference_real_trained"] = args.reference
    encoders = {n: load_checkpoint(path, args.device) for n, path in models.items()}
    base = MatchSettings(segment_min=1, segment_max=64)
    grid = [replace(base, similarity_threshold=t, segment_penalty=r, region_penalty=k)
            for t, r, k in itertools.product((0.3, 0.5, 0.7), (0.0, 1.0, 3.0), (4.0, 16.0))]
    tuning = pairs_of(args.root, "val")
    tuning = [tuning[i] for i in np.linspace(0, len(tuning) - 1, min(args.tune_pairs, len(tuning))).astype(int)]
    f1 = np.zeros(len(grid))
    zero_shot = [n for n in encoders if n in EXPERIMENTS]
    for name in zero_shot:
        f1 += [np.mean([r["f1"] for r in rows]) for rows in
               evaluate(encoders[name][0], tuning, grid, args.cache, args.device)]
        print(f"tuned {name}", flush=True)
    shared = grid[int(f1.argmax())]
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(settings=dict(default=asdict(base), shared=asdict(shared)), tuning_pairs=len(tuning),
                  missing_models=missing, checkpoints={n: str(p) for n, p in models.items()}, splits={})
    for split, group in pairs.items():
        report["splits"][split] = dict(pairs=len(group), mark_everything=mark_everything(group), models={})
        for name, (encoder, _, saved) in encoders.items():
            results = evaluate(encoder, group, [base, shared], args.cache, args.device)
            entry = dict(zero_shot=name != "reference_real_trained", epoch=saved["epoch"],
                         default=summarize(results[0]), shared=summarize(results[1]))
            report["splits"][split]["models"][name] = entry
            (args.output / f"{split}_{name}_rows.json").write_text(
                json.dumps(dict(default=results[0], shared=results[1])))
            if split == "test" and len(group) > 5:
                examples(args.output / "examples" / name, results[1], group)
            (args.output / "real.json").write_text(json.dumps(report, indent=2))
            print(split, name, json.dumps(entry["shared"]["overall"]), flush=True)


if __name__ == "__main__":
    main()
