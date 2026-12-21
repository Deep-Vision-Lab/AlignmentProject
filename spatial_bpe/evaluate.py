"""Image-to-image evaluation on aligned pairs. Transcripts and the tokenizer are never loaded.

    python -m spatial_bpe.evaluate --checkpoint run/checkpoint_best.pt --root DataSet/ArabicData \
        --catalog A_B --split val --tune
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from spatial_bpe.corpus import is_local
from spatial_bpe.data import DEFAULT_SPLITS, load_pairs, select_pairs
from spatial_bpe.images import prepare_line, source_columns
from spatial_bpe.matching import MatchSettings, match_lines
from spatial_bpe.segments import segment_embeddings
from spatial_bpe.train import load_checkpoint


@torch.no_grad()
def encode_line(encoder, path, settings, bbox=None):
    """Segment embeddings and blanks in reading order, plus geometry. Images only."""
    device = next(encoder.parameters()).device
    image, blank, geometry = prepare_line(path, encoder.config, encoder.geometry.length, bbox)
    embeddings, _ = segment_embeddings(encoder(image[None].to(device)), encoder.projection,
                                       settings.segment_min, settings.segment_max)
    return dict(embeddings=embeddings[0], blank=encoder.to_reading_order(blank, 0), geometry=geometry)


def region_columns(encoder, span, geometry):
    """Reading-order positions [start, stop) to source-image columns [x0, x1)."""
    start, stop = span
    if encoder.config.rtl:
        start, stop = encoder.geometry.length - stop, encoder.geometry.length - start
    return source_columns(*encoder.geometry.pixel_span(start, stop), geometry)


def predicted_masks(encoder, match, lines):
    masks = []
    for side, line in zip('ab', lines):
        mask = np.zeros(line['geometry']['source_size'][0], dtype=bool)
        for region in match.regions:
            x0, x1 = region_columns(encoder, region[side], line['geometry'])
            mask[max(0, x0):x1] = True
        masks.append(mask)
    return masks


def truth_columns(path, size):
    """Annotated columns. Predictions are full-height, so scoring is horizontal."""
    with Image.open(path) as image:
        if image.size != tuple(size):
            raise ValueError(f'Mask {path} does not match its line image')
        return (np.asarray(image.convert('L')) >= 128).any(axis=0)


def mask_scores(prediction, truth):
    both, either = int((prediction & truth).sum()), int((prediction | truth).sum())
    precision = both / prediction.sum() if prediction.any() else 0.
    recall = both / truth.sum() if truth.any() else 0.
    return dict(iou=both / either if either else 1., precision=float(precision), recall=float(recall),
                f1=float(2 * precision * recall / (precision + recall)) if both else 0.)


def evaluate_pairs(encoder, pairs, settings, cache=None):
    """Mean over pairs of the two sides' column metrics; masks are read after prediction."""
    rows, cache = [], {} if cache is None else cache
    for pair in pairs:
        lines = []
        for side in pair['sides']:
            if side['image'] not in cache:
                cache[side['image']] = encode_line(encoder, side['image'], settings)
            lines.append(cache[side['image']])
        match = match_lines(*(line['embeddings'] for line in lines), *(line['blank'] for line in lines), settings)
        masks = predicted_masks(encoder, match, lines)
        scores = [mask_scores(m, truth_columns(side['mask'], line['geometry']['source_size']))
                  for m, side, line in zip(masks, pair['sides'], lines)]
        rows.append(dict(id=pair['id'], annotation=pair['annotation'], regions=len(match.regions), score=match.score,
                         **{key: float(np.mean([s[key] for s in scores])) for key in scores[0]}))
    keys = ('iou', 'precision', 'recall', 'f1')
    return dict(pairs=len(rows), **{key: float(np.mean([r[key] for r in rows])) if rows else None for key in keys},
                pairs_without_region=sum(r['regions'] == 0 for r in rows)), rows


def full_mask_baseline(pairs):
    """Score of marking every column. Any useful model has to beat this."""
    scores = []
    for pair in pairs:
        for side in pair['sides']:
            with Image.open(side['mask']) as image:
                size = image.size
            scores.append(mask_scores(np.ones(size[0], bool), truth_columns(side['mask'], size)))
    return {key: float(np.mean([s[key] for s in scores])) for key in scores[0]} if scores else None


def tune(encoder, pairs, base):
    """Small grid over decision settings, chosen by F1. Use validation pairs only."""
    cache, results = {}, []
    for tau, rho, kappa in itertools.product((.3, .5, .7), (0., 1., 3.), (4., 16.)):
        settings = replace(base, similarity_threshold=tau, segment_penalty=rho, region_penalty=kappa)
        results.append((evaluate_pairs(encoder, pairs, settings, cache)[0], settings))
    return max(results, key=lambda item: item[0]['f1'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--catalog', choices=['A_B', 'A_C', 'B_C'])
    parser.add_argument('--split', default='val', choices=['train', 'val', 'test'])
    parser.add_argument('--split-file', default=str(DEFAULT_SPLITS))
    parser.add_argument('--settings', help='JSON written by an earlier --tune run')
    parser.add_argument('--tune', action='store_true')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--local-only', action='store_true', help='skip cloud placeholder files')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    if args.tune and args.split == 'test':
        parser.error('Tune on validation pairs, then pass --settings for the test split')
    encoder, _, _ = load_checkpoint(args.checkpoint, args.device)
    settings = MatchSettings(segment_min=encoder.config.segment_min, segment_max=encoder.config.segment_max)
    if args.settings:
        settings = MatchSettings(**json.loads(Path(args.settings).read_text())['settings'])
    pairs = select_pairs(load_pairs(args.root, args.split_file, args.catalog), args.split)
    held = len(pairs)
    if args.local_only:
        pairs = [p for p in pairs if all(is_local(s[k]) for s in p['sides'] for k in ('image', 'mask'))]
    pairs = pairs[:args.limit or None]
    if not pairs:
        raise SystemExit(f'No {args.split} pairs with both lines in that split')
    if args.tune:
        settings = tune(encoder, pairs, settings)[1]
    summary, rows = evaluate_pairs(encoder, pairs, settings)
    result = dict(split=args.split, catalog=args.catalog, eligible_pairs=held, summary=summary,
                  mark_everything=full_mask_baseline(pairs), settings=asdict(settings), rows=rows)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=1))
    return result


if __name__ == '__main__':
    main()
