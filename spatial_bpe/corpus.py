"""Fit the training-only tokenizer and measure what the data allows before any training.

    python -m spatial_bpe.corpus --roots DataSet/ArabicData DataSet/ArabicData2 --output configs/spatial_bpe
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from spatial_bpe.alignment import log_path_count
from spatial_bpe.config import SpatialBPEConfig
from spatial_bpe.data import DEFAULT_SPLITS, load_split_records, transcript
from spatial_bpe.geometry import feature_geometry
from spatial_bpe.images import blank_positions, load_crop
from spatial_bpe.text import FrozenBPETargets, codebook_report, train_bpe


def percentiles(values):
    return [round(float(v), 3) for v in np.percentile(values, [5, 50, 95])] if len(values) else None


def fit_targets(records, config, split_file=DEFAULT_SPLITS):
    texts = [transcript(r['side']) for r in records['train']]
    provenance = dict(split='train', lines=len(texts), split_file=Path(split_file).name,
                      split_sha256=hashlib.sha256(Path(split_file).read_bytes()).hexdigest(),
                      books=dict(collections.Counter(r['book'] for r in records['train'])))
    return FrozenBPETargets(train_bpe(texts, config.vocab_size), config.embedding_dim, config.codebook,
                            config.codebook_seed, provenance)


def whitespace_sensitivity(texts, targets):
    """Share of tokens kept, with identical extent, when a line's spaces are removed."""
    kept = total = 0
    for text in texts:
        spans = []
        for line in (text, ''.join(text.split())):
            out, position, found = targets.encode(line), 0, set()
            for token in out['tokens']:
                found.add((position, position + len(token)))
                position += len(token)
            spans.append(found)
        kept, total = kept + len(spans[0] & spans[1]), total + len(spans[0])
    return round(kept / total, 4) if total else None


def text_statistics(records, targets):
    rows = {}
    for split, items in records.items():
        for book in sorted({r['book'] for r in items}):
            texts = [transcript(r['side']) for r in items if r['book'] == book]
            encoded = [targets.encode(t) for t in texts]
            lengths = [len(e['ids']) for e in encoded if e['ids']]
            rows[f'{split}/{book}'] = dict(
                lines=len(texts), empty=sum(not e['ids'] for e in encoded),
                lines_with_unk=sum(bool(e['unknown']) for e in encoded),
                tokens_per_line=percentiles(lengths), max_tokens=max(lengths),
                letters_per_token=round(sum(len(''.join(e['tokens'])) for e in encoded) / sum(lengths), 3),
                same_tokens_without_spaces=whitespace_sensitivity(texts, targets))
    return rows


def image_statistics(records, targets, config, maxima=(16, 32, 64, 128), budget=45):
    """Blank share, distortion and exact alignment feasibility on readable sampled lines."""
    geometry, deadline = feature_geometry(config), time.monotonic() + budget

    def measure(record):
        if time.monotonic() > deadline:
            return None
        encoded = targets.encode(transcript(record['side']))
        if not encoded['ids'] or encoded['unknown']:
            return None
        gray, _, _ = load_crop(record['image'], record['bbox'], config.crop)
        blank = blank_positions(gray, geometry.length, threshold=config.blank_ink_threshold,
                                max_ink_fraction=config.blank_max_ink_fraction,
                                margin=config.blank_margin_pixels)
        stretch = (config.image_width / gray.width) / (config.image_height / gray.height)
        return record['book'], blank, len(encoded['ids']), stretch, config.image_height / gray.height

    with ThreadPoolExecutor(6) as pool:
        rows = [row for row in pool.map(measure, records) if row]
    result = {}
    for book in sorted({row[0] for row in rows}):
        mine = [row for row in rows if row[0] == book]
        blank, lengths = torch.stack([r[1] for r in mine]), torch.tensor([r[2] for r in mine])
        inked = (~blank).sum(1)
        result[book] = dict(
            lines=len(mine), blank_fraction=percentiles(blank.float().mean(1).numpy()),
            inked_positions_per_token=percentiles((inked / lengths).numpy()),
            horizontal_stretch=percentiles([r[3] for r in mine]),
            vertical_scale=percentiles([r[4] for r in mine]),
            infeasible_fraction={str(m): round(float((~torch.isfinite(
                log_path_count(blank, lengths, config.segment_min, m))).float().mean()), 4) for m in maxima},
            infeasible_without_blanks={str(m): round(float((~torch.isfinite(
                log_path_count(torch.zeros_like(blank), lengths, config.segment_min, m))).float().mean()), 4)
                for m in maxima})
    return result


def is_local(path):
    """False for cloud placeholders, which would trigger a download when read."""
    return getattr(Path(path).stat(), 'st_blocks', 1) > 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--roots', nargs='+', required=True)
    parser.add_argument('--split-file', default=str(DEFAULT_SPLITS))
    parser.add_argument('--output', required=True)
    parser.add_argument('--images-per-book', type=int, default=60, help='0 skips image statistics')
    parser.add_argument('--budget-seconds', type=float, default=45)
    args = parser.parse_args(argv)
    config = SpatialBPEConfig()
    records, _ = load_split_records(args.roots, args.split_file)
    targets = fit_targets(records, config, args.split_file)
    output = Path(args.output)
    targets.save(output)
    report = dict(codebook=codebook_report(targets.codebook), text=text_statistics(records, targets))
    if args.images_per_book:
        rng, sample = random.Random(0), []
        for book in sorted({r['book'] for r in records['train']}):
            local = [r for r in records['train'] if r['book'] == book and is_local(r['image'])]
            sample += rng.sample(local, min(args.images_per_book, len(local)))
        rng.shuffle(sample)  # a time budget then cuts every book equally
        report['images'] = image_statistics(sample, targets, config, budget=args.budget_seconds)
    (output / 'corpus_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
