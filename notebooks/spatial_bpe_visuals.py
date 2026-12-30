"""Shared pieces of the spatial BPE notebooks: assets on disk, held-out pairs, pair figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from spatial_bpe.corpus import is_local
from spatial_bpe.data import load_pairs
from spatial_bpe.evaluate import region_columns, truth_columns
from spatial_bpe.images import load_crop, to_source_x

BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e7e7e7'
STYLE = {'figure.facecolor': 'white', 'axes.spines.top': False, 'axes.spines.right': False,
         'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
         'text.color': INK, 'axes.titlesize': 10, 'axes.titlelocation': 'left', 'axes.grid': False,
         'grid.color': GRID, 'legend.frameon': False, 'figure.dpi': 90}


def arabic_label(text):
    """Shape Arabic for matplotlib when the optional display packages are installed."""
    try:
        from arabic_reshaper import ArabicReshaper
        from bidi.algorithm import get_display
        # The one-glyph form of الله is missing from matplotlib's default font.
        return get_display(ArabicReshaper({'ARABIC LIGATURE ALLAH': False}).reshape(text))
    except ImportError:
        return text


def asset_root(root, folder):
    """The checkout holding `folder`; a git worktree falls back to the main checkout beside it."""
    for base in (Path(root), Path(root).parent / 'AlignmentProject'):
        if (base / folder).is_dir():
            return base
    raise FileNotFoundError(f'{folder} not found in {root} or in the AlignmentProject folder beside it')


def text_is_local(record):
    """True when the transcript can be read without downloading a cloud placeholder."""
    side = record['side']
    return side.get('raw_text') is not None or is_local(side['text'])


def held_out_pairs(dataset, copies=None):
    """Manually annotated A/B pairs with no line in the training split, readable from disk.

    `copies` is an optional folder with imagesA, imagesB, masksA and masksB holding saved copies
    of pairs whose originals are cloud placeholders. A line outside the saved split was never
    trained on, so it is accepted; `splits` in each pair shows it as None.
    """
    result, unavailable = [], 0
    for pair in load_pairs(dataset, catalog='A_B'):
        if pair['annotation'] != 'manual' or 'train' in pair['splits']:
            continue
        choices = [pair['sides']]
        if copies is not None:
            choices.append([dict(side, image=str(Path(copies) / f'images{n}' / f'{pair["id"]}.png'),
                                 mask=str(Path(copies) / f'masks{n}' / f'{pair["id"]}.png'))
                            for side, n in zip(pair['sides'], 'AB')])
        for sides in choices:
            files = [Path(side[key]) for side in sides for key in ('image', 'mask')]
            if all(file.is_file() and is_local(file) for file in files):
                result.append(dict(pair, sides=sides))
                break
        else:
            unavailable += 1
    return sorted(result, key=lambda pair: pair['id']), unavailable


def shared_positions(encoder, side, line):
    """[T] bool in reading order: positions whose centre lies in the annotated shared columns."""
    truth = truth_columns(side['mask'], line['geometry']['source_size'])
    centres = (np.arange(encoder.geometry.length) + .5) * encoder.geometry.stride
    columns = [min(len(truth) - 1, int(to_source_x(x, line['geometry']))) for x in centres]
    inside = truth[columns]
    return inside[::-1].copy() if encoder.config.rtl else inside


def separation(encoder, pair, lines, duration, minimum=1):
    """Does the best match on the other line tell shared ink from unshared ink?

    Every written segment of `duration` positions gets its highest cosine on the other line.
    Returns those scores for segments fully inside, and fully outside, the annotated span.
    """
    embeddings = [line['embeddings'][duration - 1:, duration - minimum] for line in lines]
    cosine = embeddings[0] @ embeddings[1].T
    scores = dict(inside=[], outside=[])
    for side, line, best in zip(pair['sides'], lines, (cosine.max(1).values, cosine.max(0).values)):
        shared = torch.from_numpy(shared_positions(encoder, side, line)).unfold(0, duration, 1)
        written = ~line['blank'].cpu().unfold(0, duration, 1).all(1)
        scores['inside'].append(best[shared.all(1) & written])
        scores['outside'].append(best[~shared.any(1) & written])
    return {key: torch.cat(value).cpu().numpy() for key, value in scores.items()}


def auc(positive, negative):
    """Chance that a positive score exceeds a negative one; ties count half."""
    if not len(positive) or not len(negative):
        return float('nan')
    ordered = np.sort(negative)
    rank = (np.searchsorted(ordered, positive, 'left') + np.searchsorted(ordered, positive, 'right')) / 2
    return float(rank.mean() / len(ordered))


def plot_pair(encoder, pair, lines, match, duration=16, minimum=1, title='', cosine_threshold=None):
    """Both lines with numbered matched segments and annotation bars, above the cosine grid.

    With `cosine_threshold`, grid cells below it are left blank.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch

    figure = plt.figure(figsize=(14, 8.6))
    grid = figure.add_gridspec(3, 1, height_ratios=(1, 1, 3), hspace=.38)
    palette, axes = plt.get_cmap('tab10'), []
    segments = [segment for region in match.regions for segment in region['segments']]
    for row, (key, side, line) in enumerate(zip('ab', pair['sides'], lines)):
        ax = figure.add_subplot(grid[row])
        axes.append(ax)
        source, _, (width, height) = load_crop(side['image'], crop='none')
        truth = truth_columns(side['mask'], (width, height))
        ax.imshow(source, cmap='gray', aspect='auto', extent=(0, width, height, 0))
        for region in match.regions:
            x0, x1 = region_columns(encoder, region[key], line['geometry'])
            ax.axvspan(x0, x1, color=ORANGE, alpha=.10, lw=0)
        for number, segment in enumerate(segments):
            span = segment[:2] if key == 'a' else segment[2:4]
            x0, x1 = region_columns(encoder, span, line['geometry'])
            ax.axvspan(x0, x1, color=palette(number % 10), alpha=.28, lw=0)
            ax.text((x0 + x1) / 2, height * .1, str(number + 1), ha='center', va='center', fontsize=7, color=INK)
        ax.fill_between(np.arange(width), height * 1.02, height * 1.12, where=truth, color=BLUE, lw=0)
        ax.set(xlim=(0, width), ylim=(height * 1.12, 0), xticks=[], yticks=[],
               title=f'Line {key.upper()}: matched segments (same number and color = matched), '
                     'blue bar = annotated shared text')
    for number, (a0, a1, b0, b1, _) in enumerate(segments):
        ends = [np.mean(region_columns(encoder, span, line['geometry']))
                for span, line in zip(((a0, a1), (b0, b1)), lines)]
        bottom, top = axes[0].get_ylim()[0], 0
        figure.add_artist(ConnectionPatch((ends[0], bottom), (ends[1], top), 'data', 'data', axesA=axes[0],
                                          axesB=axes[1], color=palette(number % 10), lw=.8, alpha=.7))
    ax = figure.add_subplot(grid[2])
    a, b = (line['embeddings'][duration - 1:, duration - minimum].cpu() for line in lines)
    cosine, kept = (a @ b.T).numpy(), ''
    if cosine_threshold is None:
        shown = ax.imshow(cosine, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto', interpolation='nearest')
    else:
        above = cosine >= cosine_threshold
        shown = ax.imshow(np.ma.masked_where(~above, cosine), cmap='Reds', vmin=cosine_threshold - .1, vmax=1,
                          aspect='auto', interpolation='nearest')
        kept = f' Only cosine >= {cosine_threshold} is colored ({above.mean():.1%} of cells).'
    for a0, a1, b0, b1, _ in segments:
        ax.plot((b0 - duration / 2, b1 - duration / 2), (a0 - duration / 2, a1 - duration / 2), color='black', lw=1.6)
    shared = [np.flatnonzero(shared_positions(encoder, side, line)) for side, line in zip(pair['sides'], lines)]
    if all(map(len, shared)):
        (y0, y1), (x0, x1) = ((s[0] - duration / 2, s[-1] - duration / 2) for s in shared)
        ax.plot((x0, x1, x1, x0, x0), (y0, y0, y1, y1, y0), color='#0a8f3c', lw=1.6, ls='--')
    ax.set(xlim=(-.5, len(b) - .5), ylim=(len(a) - .5, -.5), xlabel='Line B position, reading order',
           ylabel='Line A position, reading order',
           title=f'Cosine of {duration}-position segments. Black = matcher path, green box = annotated shared text.' + kept)
    figure.colorbar(shown, ax=ax, pad=.01, label='cosine')
    figure.suptitle(title or pair['id'], x=.125, ha='left', fontsize=11)
    return figure
