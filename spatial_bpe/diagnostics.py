"""Representation measurements. These read transcripts and boxes; inference code never imports this."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from spatial_bpe.alignment import best_path, segment_token_costs
from spatial_bpe.corpus import is_local
from spatial_bpe.data import transcript
from spatial_bpe.images import prepare_line
from spatial_bpe.segments import segment_embeddings
from spatial_bpe.text import normalize_text


def variance_statistics(vectors):
    """Centered covariance summary. Effective rank is exp(entropy of the normalized spectrum)."""
    x = torch.as_tensor(vectors).detach().cpu().double()
    x = x - x.mean(0, keepdim=True)
    eigenvalues = torch.linalg.svdvals(x).square() / len(x)
    total = float(eigenvalues.sum())
    share = eigenvalues / total if total else eigenvalues
    positive = share[share > 0]
    rank = float(torch.exp(-(positive * positive.log()).sum())) if total else 0.
    limit = min(x.shape[1], len(x) - 1)
    return dict(total_variance=total, coordinate_variance=x.square().mean(0).numpy(),
                eigenvalues=eigenvalues.numpy(), effective_rank=rank,
                normalized_effective_rank=rank / limit if limit else math.nan)


def load_subwords(record):
    """Verified labelled boxes of one line in reading order, or None if they do not spell it."""
    path = Path(record['image'])
    path = path.parents[1] / 'BoundingBoxes' / f'{path.stem}.json'
    if not path.is_file() or not is_local(path):
        return None
    boxes = [(normalize_text(b['text']).replace(' ', ''), b['line_bbox_xyxy'][0], b['line_bbox_xyxy'][2])
             for b in json.loads(path.read_text(encoding='utf-8'))['subwords']
             if b['status'] == 'VERIFIED_SOURCE_CROP_PIXELS']
    boxes = [box for box in boxes if box[0] and box[2] > box[1]]
    expected = normalize_text(transcript(record['side'])).replace(' ', '')
    return boxes if boxes and ''.join(b[0] for b in boxes) == expected else None


def box_positions(encoder, x0, x1, geometry):
    """Source columns [x0,x1) to reading-order positions [start,stop)."""
    length, scale = encoder.geometry.length, geometry['scale_x'] / encoder.geometry.stride
    left = geometry['crop'][0]
    start = min(length - 1, max(0, math.floor((x0 - left) * scale)))
    stop = min(length, max(start + 1, math.ceil((x1 - left) * scale)))
    return (length - stop, length - start) if encoder.config.rtl else (start, stop)


@torch.no_grad()
def subword_representations(encoder, records):
    """Mean feature of every labelled subword at each stage: {stage: [n,D]} plus labels."""
    stages, labels = {}, []
    for number, record in enumerate(records):
        boxes = load_subwords(record)
        if boxes is None:
            continue
        image, _, geometry = prepare_line(record['image'], encoder.config, encoder.geometry.length, record['bbox'])
        contextual, out = encoder(image[None], return_stages=True)
        named = {'CNN columns': out.get('cnn_columns', out['transformer_input']),
                 **{f'Transformer layer {i}': v for i, v in enumerate(out['transformer_layers'], 1)},
                 'Transformer output': contextual}
        for text, x0, x1 in boxes:
            start, stop = box_positions(encoder, x0, x1, geometry)
            for name, value in named.items():
                stages.setdefault(name, []).append(value[0, start:stop].mean(0))
            stages.setdefault('Final 128D', []).append(
                F.normalize(encoder.projection(contextual[0, start:stop].mean(0)), dim=0))
            labels.append(dict(text=text, book=record['book'], line=number, positions=stop - start))
    return {name: torch.stack(rows) for name, rows in stages.items()}, labels


def _anchored_auc(cosine, text, allowed):
    """Chance that an anchor is closer to its own text than to another, averaged over texts.

    Conditioning on the anchor and averaging by text keeps a few very frequent, very short
    subwords from deciding the result.
    """
    scores = {}
    for i in range(len(text)):
        same = cosine[i, allowed[i] & (text == text[i])]
        other = np.sort(cosine[i, allowed[i] & (text != text[i])])
        if len(same) and len(other):
            rank = (np.searchsorted(other, same, 'left') + np.searchsorted(other, same, 'right')) / 2
            scores.setdefault(text[i], []).append(rank.mean() / len(other))
    return float(np.mean([np.mean(v) for v in scores.values()])) if scores else math.nan


def identity_separation(vectors, labels):
    """Same-text against different-text cosine, over subwords from different lines only."""
    unit = F.normalize(vectors.double(), dim=1)
    cosine = (unit @ unit.T).numpy()
    text = np.array([row['text'] for row in labels])
    book, line = np.array([r['book'] for r in labels]), np.array([r['line'] for r in labels])
    apart, same, cross = line[:, None] != line[None], text[:, None] == text[None], book[:, None] != book[None]
    mean = lambda mask: float(cosine[mask].mean()) if mask.any() else math.nan
    nearest = np.where(apart & ~same, cosine, -np.inf).max(1)
    return dict(same_text=mean(apart & same), different_text=mean(apart & ~same),
                auc=_anchored_auc(cosine, text, apart),
                same_text_across_books=mean(apart & same & cross),
                different_text_across_books=mean(apart & ~same & cross),
                auc_across_books=_anchored_auc(cosine, text, apart & cross),
                nearest_different=float(nearest[np.isfinite(nearest)].mean()) if np.isfinite(nearest).any() else math.nan,
                same_pairs=int((apart & same).sum()) // 2, cross_book_pairs=int((apart & same & cross).sum()) // 2)


def collapse_loss(texts, targets):
    """Training loss of the best constant embedding, i.e. of a fully collapsed encoder.

    With one vector v for every segment, all paths of a line cost the same, so the
    path-normalized loss is exactly mean_lines mean_k (1 - v.e_k), minimized at 1 - |mean target|.
    """
    rows = [targets(out['ids']).mean(0) for out in map(targets.encode, texts) if out['ids'] and not out['unknown']]
    return float(1 - torch.stack(rows).double().mean(0).norm())


def token_accuracy(final, labels, targets):
    """Nearest-codebook accuracy on subwords that are exactly one BPE token."""
    vocabulary = {targets.id_to_token[i]: row for i, row in targets.token_to_row.items()}
    index = [i for i, row in enumerate(labels) if row['text'] in vocabulary]
    if not index:
        return dict(subwords=0)
    truth = np.array([vocabulary[labels[i]['text']] for i in index])
    guess = (final[index] @ targets.codebook.cpu().T).argmax(1).numpy()
    return dict(subwords=len(index), top1=float((guess == truth).mean()),
                majority_class=float(np.bincount(truth).max() / len(truth)), distinct_predictions=len(set(guess)))


@torch.no_grad()
def align_line(encoder, targets, record):
    """Best image-to-text path of one line, with everything needed to draw or score it."""
    c = encoder.config
    image, blank, geometry = prepare_line(record['image'], c, encoder.geometry.length, record['bbox'])
    blank = encoder.to_reading_order(blank, 0) & c.allow_blanks
    encoded = targets.encode(transcript(record['side']))
    embeddings, _ = segment_embeddings(encoder(image[None]), encoder.projection, c.segment_min, c.segment_max)
    costs = segment_token_costs(embeddings, targets(encoded['ids'])[None])[0]
    cost, path = best_path(costs, blank, c.segment_min, c.blank_cost)
    return dict(image=image, blank=blank, geometry=geometry, encoded=encoded, path=path,
                cost_per_token=cost / len(path))


def localization(encoder, aligned, boxes):
    """Mean share of each token's segment lying inside the boxes that hold its letters.

    `equal_split` scores the same tokens spread evenly over the line, ignoring the image.
    """
    owner = [i for i, box in enumerate(boxes) for _ in box[0]]
    spans = [box_positions(encoder, x0, x1, aligned['geometry']) for _, x0, x1 in boxes]
    length, count, letter, scores, even = encoder.geometry.length, len(aligned['path']), 0, [], []
    for (start, stop, k), token in zip(aligned['path'], aligned['encoded']['tokens']):
        inside = np.zeros(length, bool)
        for i in set(owner[letter:letter + len(token)]):
            inside[slice(*spans[i])] = True
        letter += len(token)
        scores.append(inside[start:stop].mean())
        a = round(k * length / count)
        even.append(inside[a:max(a + 1, round((k + 1) * length / count))].mean())
    return float(np.mean(scores)), float(np.mean(even))
