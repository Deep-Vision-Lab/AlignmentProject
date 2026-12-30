"""Pieces of the synthetic-supervised evaluation notebook: real pairs of both datasets and parallel workers.

The model, the matcher and the scores are the existing ones in `spatial_bpe`; nothing is changed here.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import zipfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from notebooks.spatial_bpe_visuals import auc, separation
from spatial_bpe.corpus import is_local
from spatial_bpe.data import load_pairs
from spatial_bpe.evaluate import evaluate_pairs
from spatial_bpe.images import MEAN, STD, load_crop, prepare_line
from spatial_bpe.matching import MatchSettings
from spatial_bpe.segments import segment_embeddings
from spatial_bpe.train import load_checkpoint


def pairs_on_disk(pairs):
    return [p for p in pairs if all(Path(s[k]).is_file() and is_local(s[k]) for s in p['sides'] for k in ('image', 'mask'))]


def arabicdata2_pairs(root, cache):
    """All P3475/P400 pairs. When the folder holds cloud placeholders, the local zip beside it is unpacked to `cache`."""
    root, cache = Path(root), Path(cache)
    pairs = load_pairs(root)
    archive = root.with_suffix('.zip')
    if len(pairs_on_disk(pairs)) < len(pairs) and archive.is_file() and is_local(archive):
        if not (cache / root.name / 'alignedPairs/manifest.json').is_file():
            with zipfile.ZipFile(archive) as source:
                source.extractall(cache, [n for n in source.namelist() if n.startswith(f'{root.name}/alignedPairs/')])
        pairs = load_pairs(cache / root.name)
    return sorted(pairs_on_disk(pairs), key=lambda pair: pair['id'])


def evenly_spaced(items, count):
    """`count` items spread over the whole list, or all of them when count is 0."""
    return [items[i] for i in np.linspace(0, len(items) - 1, min(count or len(items), len(items))).astype(int)]


def prepare_image(path, config, length, white_paper=False, bbox=None):
    """`prepare_line`, optionally with the gray levels stretched so that paper is white and ink is black."""
    image, blank, geometry = prepare_line(path, config, length, bbox)
    if white_paper:
        # Dark ink on lighter paper in all four books. The median is paper even when dark frames fill the border,
        # where the border-based tone of `ink_mask` would pick the frame.
        pixels = np.asarray(load_crop(path, bbox, config.crop)[0], dtype=np.float32) / 255.
        ink, paper = float(np.percentile(pixels, 1)), float(np.median(pixels))
        image = ((image * STD + MEAN - ink) / max(paper - ink, 1e-3)).clamp(0, 1)
        image = (image - MEAN) / STD
    return image, blank, geometry


@torch.no_grad()
def encode(encoder, path, settings, white_paper=False):
    """`spatial_bpe.evaluate.encode_line` with the optional paper step."""
    image, blank, geometry = prepare_image(path, encoder.config, encoder.geometry.length, white_paper)
    embeddings, _ = segment_embeddings(encoder(image[None]), encoder.projection, settings.segment_min, settings.segment_max)
    return dict(embeddings=embeddings[0], blank=encoder.to_reading_order(blank, 0), geometry=geometry)


def _start(checkpoints, seed):
    """Every worker loads the models once. `None` as a checkpoint means the untrained starting point."""
    global MODELS
    from spatial_bpe.encoder import SpatialEncoder
    torch.set_num_threads(1)
    MODELS = {name: load_checkpoint(path)[0] for name, path in checkpoints.items() if path}
    for name in (n for n, path in checkpoints.items() if not path):
        torch.manual_seed(seed)
        MODELS[name] = SpatialEncoder(next(iter(MODELS.values())).config).eval()


def _separate(task):
    name, model, white_paper, pair, durations = task
    encoder = MODELS[model]
    settings = MatchSettings(segment_min=encoder.config.segment_min, segment_max=encoder.config.segment_max)
    lines = [encode(encoder, side['image'], settings, white_paper) for side in pair['sides']]
    rows = []
    for duration in durations:
        scores = separation(encoder, pair, lines, duration, settings.segment_min)
        rows.append(dict(model=name, id=pair['id'], segment_positions=duration, auc=auc(scores['inside'], scores['outside']),
                         shared_cosine=float(scores['inside'].mean()) if len(scores['inside']) else float('nan'),
                         unshared_cosine=float(scores['outside'].mean()) if len(scores['outside']) else float('nan')))
    return rows


def _match(task):
    name, model, white_paper, pair, thresholds = task
    encoder, rows = MODELS[model], []
    cache = {side['image']: encode(encoder, side['image'], MatchSettings(), white_paper) for side in pair['sides']}
    for threshold in thresholds:
        settings = MatchSettings(similarity_threshold=threshold, segment_min=encoder.config.segment_min,
                                 segment_max=encoder.config.segment_max)
        rows.append(dict(model=name, threshold=threshold, **evaluate_pairs(encoder, [pair], settings, cache)[1][0]))
    return rows


class Workers:
    """Processes that score one pair per task, started only when something has to be computed.

    Variants are {name: (model, white_paper)}. Scores are kept in `store` and reused while the weights, pairs,
    variants, settings and scoring code are the same; `rerun=True` computes them again.
    """

    def __init__(self, checkpoints, seed, store, processes=4, rerun=False):
        self.checkpoints, self.seed, self.processes = checkpoints, seed, processes
        self.store, self.rerun, self.pool = Path(store), rerun, None

    def key(self, function, variants, pairs, values):
        files = sorted((Path(__file__).resolve().parents[1] / 'spatial_bpe').glob('*.py'))
        files += [path for path in self.checkpoints.values() if path]
        code = ''.join(map(inspect.getsource, (function, encode, prepare_image, _start)))
        sides = [[p['id'], [[str(s['image']), str(s['mask'])] for s in p['sides']]] for p in pairs]
        content = [[hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files], code, variants, sides, values, self.seed]
        return hashlib.sha256(json.dumps(content).encode()).hexdigest()[:16]

    def _run(self, function, variants, pairs, values):
        file = self.store / f'{function.__name__.strip("_")}_{self.key(function, variants, pairs, values)}.csv'
        if file.is_file() and not self.rerun:
            return pd.read_csv(file, float_precision='round_trip')
        if self.pool is None:
            self.pool = get_context('spawn').Pool(self.processes, _start, (self.checkpoints, self.seed))
        tasks = [(name, model, white, pair, values) for pair in pairs for name, (model, white) in variants.items()]
        table = pd.DataFrame([row for rows in self.pool.imap(function, tasks) for row in rows])
        self.store.mkdir(parents=True, exist_ok=True)
        table.to_csv(file, index=False)
        return table

    def separation(self, variants, pairs, durations):
        return self._run(_separate, variants, pairs, durations)

    def match(self, variants, pairs, thresholds):
        """Stored per threshold, so adding one computes only that one."""
        return pd.concat([self._run(_match, variants, pairs, (t,)) for t in thresholds], ignore_index=True)

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None


def interval(values, repeats=2000, seed=0):
    """Mean with a 95% bootstrap interval over pairs. Pairs can share a line, so it is slightly too narrow."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    means = np.random.default_rng(seed).choice(values, (repeats, len(values))).mean(1)
    return values.mean(), *np.percentile(means, (2.5, 97.5))
