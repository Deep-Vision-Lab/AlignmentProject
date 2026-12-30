"""Pairs of unseen synthetic lines that share part of their text, with exact masks, and a perfect reader.

The pairs have the format of the real A/B pairs, so the matcher, the scores and the figures are the existing ones.
"""
from __future__ import annotations

import difflib
import hashlib
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.nn import functional as F

from notebooks import synthetic_evaluation as base
from notebooks.spatial_bpe_visuals import auc, separation
from scripts.synthetic_ground_truth.labels import TEXT
from scripts.synthetic_ground_truth.train import SavedLines
from spatial_bpe.evaluate import evaluate_pairs
from spatial_bpe.images import prepare_line
from spatial_bpe.matching import MatchSettings


def shared_letters(a, b):
    """Best local alignment of two texts, ignoring spaces: (score, letters [start, stop) in a, the same in b).

    A matching letter counts 1, a different, missing or extra one -1. The transcripts often place spaces differently
    or misspell a word inside the same passage, and such a passage is shared text.
    """
    a, b = a.replace(' ', ''), b.replace(' ', '')
    previous, best = [(0, 0, j) for j in range(len(b) + 1)], (0, (0, 0), (0, 0))  # score, start in a, start in b
    for i, x in enumerate(a, 1):
        row = [(0, i, 0)]
        for j, y in enumerate(b, 1):
            score, *start = max(((previous[j - 1][0] + (1 if x == y else -1), *previous[j - 1][1:]),
                                 (previous[j][0] - 1, *previous[j][1:]), (row[-1][0] - 1, *row[-1][1:])), key=lambda c: c[0])
            row.append((score, *start) if score > 0 else (0, i, j))
            if score > best[0]:
                best = (score, (start[0], i), (start[1], j))
        previous = row
    return best


def whole_words(text, letters):
    """Characters [start, stop) of the words of which at least half the letters lie in the range."""
    kept, seen, position = [], 0, 0
    for word in text.split(' '):
        inside = min(letters[1], seen + len(word)) - max(letters[0], seen)
        if word and inside * 2 >= len(word):
            kept += [position, position + len(word)]
        seen, position = seen + len(word), position + len(word) + 1
    return min(kept), max(kept)


def shared_phrases(texts, min_words=3, max_share=.8):
    """[(i, j, characters in i, characters in j)] of the passage shared by two texts.

    Pairs have at least `min_words` identical consecutive words. The passage around them may continue with small spelling
    differences, and is at most `max_share` of either text, so that each line also has other text.
    """
    words, found = [t.split() for t in texts], []
    sets = [set(w) for w in words]
    for i, j in itertools.combinations(range(len(texts)), 2):
        if len(sets[i] & sets[j]) < min_words:
            continue
        if difflib.SequenceMatcher(None, words[i], words[j], autojunk=False).find_longest_match().size < min_words:
            continue
        _, *letters = shared_letters(texts[i], texts[j])
        spans = [whole_words(texts[k], part) for k, part in zip((i, j), letters)]
        if all(stop - start <= max_share * len(texts[k]) for k, (start, stop) in zip((i, j), spans)):
            found.append((i, j, *spans))
    return found


def phrase_columns(root, row, span):
    """Image columns [x0, x1) of the ink owned by the tokens of a character span."""
    owners = [k for k, (a, b) in zip(row['occurrences'], row['offsets']) if span[0] <= a and b <= span[1]]
    with Image.open(Path(root) / 'masks' / f"{row['uid']}.png") as image:
        columns = np.flatnonzero(np.isin(np.asarray(image), owners).any(0))
    return int(columns[0]), int(columns[-1]) + 1


def _side(root, folder, row, columns, span=(0, 0)):
    # The columns are part of the name, so saved scores can never belong to another mask.
    path = Path(folder) / f"{row['uid']}_{columns[0]}_{columns[1]}.png"
    image = Path(root) / 'images' / f"{row['uid']}.png"
    if not path.is_file():
        with Image.open(image) as source:
            mask = np.zeros(source.size[::-1], np.uint8)
        mask[:, slice(*columns)] = 255
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(path)
    return dict(image=str(image), mask=str(path), row=row, shared=row['text'][slice(*span)])


def synthetic_pairs(root, rows, folder):
    """{'Same font', 'Different fonts', 'Unrelated lines'}: pairs of different unseen source lines."""
    fonts = {}
    for row in rows:
        fonts.setdefault(row['source'], {})[row['font']] = row
    lines = [f for f in fonts.values() if len(f) == len({r['font'] for r in rows})]
    count = len(lines[0])
    phrases = shared_phrases([f[0]['text'] for f in lines])
    result = {'Same font': [], 'Different fonts': [], 'Unrelated lines': []}
    for number, (i, j, a, b) in enumerate(phrases):
        first = number % count
        second = (first + 1 + number // count % (count - 1)) % count
        for name, font in (('Same font', first), ('Different fonts', second)):
            chosen = [(lines[i][first], a), (lines[j][font], b)]
            result[name].append(dict(
                id=f"{name.split()[0].lower()}_{number:03d}", annotation='exact',
                sides=[_side(root, folder, r, phrase_columns(root, r, span), span) for r, span in chosen]))
        # The next line without a common word or passage.
        text = lines[i][0]['text']
        candidates = (phrases[k % len(phrases)][1] for k in range(number + 1, number + len(phrases)))
        other = next(k for k in candidates if not set(text.split()) & set(lines[k][0]['text'].split())
                     and shared_letters(text, lines[k][0]['text'])[0] < 10)
        result['Unrelated lines'].append(dict(
            id=f'unrelated_{number:03d}', annotation='exact',
            sides=[_side(root, folder, r, (0, 0)) for r in (lines[i][first], lines[other][second])]))
    return result


def perfect_segments(tokens, codebook, minimum, maximum):
    """[T,N,E] segment embeddings, by end position, of a model that reads every position correctly.

    tokens [T,V] are the stored soft targets, zero on paper. A segment is the normalized mean of its true token vectors.
    """
    vectors = F.normalize(tokens @ codebook, dim=-1)
    total = torch.cat((vectors.new_zeros(1, vectors.shape[1]), vectors.cumsum(0)))
    ends = torch.arange(1, len(total))
    starts = (ends[:, None] - torch.arange(minimum, maximum + 1)[None]).clamp_min(0)
    return F.normalize(total[ends][:, None] - total[starts], dim=-1)


def perfect_line(encoder, image):
    """Like `encode`, with the true tokens in place of the encoder's output."""
    image, c = Path(image), encoder.config
    with np.load(image.parents[1] / 'targets' / f'{image.stem}.npz', allow_pickle=False) as target:
        tokens = torch.from_numpy(target['column_vocab'])
    _, blank, geometry = prepare_line(image, c, encoder.geometry.length)
    codebook = torch.from_numpy(np.load(TEXT / 'codebook.npy')).float()
    return dict(embeddings=perfect_segments(tokens, codebook, c.segment_min, c.segment_max),
                blank=encoder.to_reading_order(blank, 0), geometry=geometry)


def _match_perfect(task):
    """Worker task: the existing matcher and scores on perfectly read lines."""
    name, model, _, pair, thresholds = task
    encoder = base.MODELS[model]
    c, cache = encoder.config, {side['image']: perfect_line(encoder, side['image']) for side in pair['sides']}
    return [dict(model=name, threshold=t, **evaluate_pairs(encoder, [pair], MatchSettings(
        similarity_threshold=t, segment_min=c.segment_min, segment_max=c.segment_max), cache)[1][0]) for t in thresholds]


def _separate_perfect(task):
    name, model, _, pair, durations = task
    encoder = base.MODELS[model]
    lines, rows = [perfect_line(encoder, side['image']) for side in pair['sides']], []
    for duration in durations:
        s = separation(encoder, pair, lines, duration, encoder.config.segment_min)
        rows.append(dict(model=name, id=pair['id'], segment_positions=duration, auc=auc(s['inside'], s['outside']),
                         shared_cosine=float(s['inside'].mean()), unshared_cosine=float(s['outside'].mean())))
    return rows


class PairWorkers(base.Workers):
    """`Workers` that can also score the perfect reader. Changing this file computes the scores again."""

    def key(self, *arguments):
        content = super().key(*arguments) + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def perfect_separation(self, variants, pairs, durations):
        return self._run(_separate_perfect, variants, pairs, durations)

    def perfect_match(self, variants, pairs, thresholds):
        return pd.concat([self._run(_match_perfect, variants, pairs, (t,)) for t in thresholds], ignore_index=True)


@torch.no_grad()
def read_lines(encoder, targets, root, rows, device='cpu', batch=16):
    """Nearest token of every inked position and of every whole token, against the stored truth.

    A whole token is pooled over its true positions, like the labelled subwords of the real lines.
    Returns one dict per line; `hit` is [T] in reading order, 1 right, 0 wrong and -1 on paper.
    """
    data, result = SavedLines(root, rows), []
    encoder.to(device)
    codebook = targets.codebook.to(device).float()
    for start in range(0, len(rows), batch):
        part = rows[start:start + batch]
        images, y, valid = map(torch.stack, zip(*(data[start + n] for n in range(len(part)))))
        hidden = encoder(images.to(device))
        guess = (F.normalize(encoder.projection(hidden), dim=-1) @ codebook.T).argmax(-1).cpu()
        hits = torch.where(valid, (guess == y.argmax(-1)).long(), -1)
        for row, hit, feature, inked in zip(part, hits, hidden, valid):
            with np.load(Path(root) / 'targets' / f"{row['uid']}.npz", allow_pickle=False) as target:
                owner = torch.from_numpy(target['column_occ']).argmax(1)
            member = F.one_hot(owner, len(row['rows'])).T.float() * inked
            seen = member.sum(1) > 0  # a very thin token can own no position
            pooled = (member[seen] / member[seen].sum(1, keepdim=True)).to(device) @ feature
            token = (F.normalize(encoder.projection(pooled), dim=-1) @ codebook.T).argmax(-1).cpu()
            truth = torch.tensor(row['rows'])[seen]
            result.append(dict(font=row['font_name'].split('-')[0], hit=hit.numpy(), token_hit=(token == truth).numpy(),
                               token_truth=truth.numpy()))
    encoder.to('cpu')
    return result
