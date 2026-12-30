"""Single windows of synthetic lines: the token the model reads in them and the features after every layer.

Windows are numbered in reading order, so 0 is the rightmost. The model is run unchanged on the whole line.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from notebooks.spatial_bpe_visuals import INK, MUTED, arabic_label
from scripts.synthetic_ground_truth.train import SavedLines
from spatial_bpe.encoder import columns

RIGHT, WRONG = '#0a8f3c', '#d03b3b'


def window_start(encoder, window):
    """Left pixel of a window."""
    return encoder.geometry.starts[::-1 if encoder.config.rtl else 1][window]


def window_positions(encoder, window):
    """Reading-order positions of one window, listed from its physical left to right."""
    g = encoder.geometry
    physical = g.index[len(g.starts) - 1 - window if encoder.config.rtl else window]
    return g.length - 1 - physical if encoder.config.rtl else physical


@torch.no_grad()
def layer_outputs(encoder, image):
    """{layer: [positions, features]} of one line in reading order, after every step of the encoder."""
    caught, handles, many = {}, [], len(encoder.cnn.layers) > 2
    for n, module in enumerate(encoder.cnn.layers):
        name = ('Convolution' if n % 2 == 0 else type(module).__name__) + (f' {n // 2 + 1}' if many else '')
        handles.append(module.register_forward_hook(lambda m, a, out, name=name: caught.__setitem__(name, out)))
    for n, layer in enumerate(encoder.transformer.layers, 1):  # norm2 receives the sum of its input and attention
        handles.append(layer.norm2.register_forward_pre_hook(lambda m, a, n=n: caught.__setitem__(n, a[0])))
    try:
        final, stages = encoder(image[None], return_stages=True)
    finally:
        for handle in handles:
            handle.remove()
    rows = {name: encoder.to_reading_order(columns(encoder.reconcile(value.unflatten(0, (1, -1)))))[0]
            for name, value in caught.items() if isinstance(name, str)}
    for n, value in enumerate(stages['transformer_layers'], 1):
        rows[f'Attention {n}'], rows[f'Feed-forward {n}'] = caught[n][0], value[0]
    return {**rows, 'LayerNorm': final[0], 'Final 128D': encoder.projection(final[0])}


def load_line(root, row):
    """Image, true token share of every position and window, and which of them hold ink."""
    image, tokens, valid = SavedLines(root, [row])[0]
    with np.load(Path(root) / 'targets' / f"{row['uid']}.npz", allow_pickle=False) as target:
        window = torch.from_numpy(target['window_vocab'])
    return dict(row=row, image=image, tokens=tokens, valid=valid, window=window)


def clear_windows(line, count, share=.8):
    """`count` evenly spaced windows in which one token owns at least `share` of the ink. Never looks at a model."""
    found = torch.nonzero(line['window'].max(1).values >= share).flatten()
    return found[torch.linspace(0, len(found) - 1, count + 2)[1:-1].round().long()].tolist()


def read_window(encoder, layers, line, codebook, window):
    """What the model reads: cosines to all tokens for the whole window, and the nearest token of each position.

    The window is pooled over its inked positions before the projection, as the matcher does for a segment.
    `positions` is physical left to right, -1 on paper.
    """
    p = window_positions(encoder, window)
    ink = line['valid'][p]
    if not ink.any():
        raise ValueError(f'Window {window} holds no ink')
    with torch.no_grad():
        vector = F.normalize(encoder.projection(layers['LayerNorm'][p][ink].mean(0)), dim=0)
    nearest = (F.normalize(layers['Final 128D'][p], dim=1) @ codebook.T).argmax(1)
    return dict(vector=vector, cosine=codebook @ vector, positions=torch.where(ink, nearest, -1),
                truth=torch.where(ink, line['tokens'][p].argmax(1), -1))


@torch.no_grad()
def layer_reading(encoder, codebook, lines):
    """Two scores over many lines: {'windows': share read correctly, 'layers': {layer: share}}.

    `windows`: the nearest token of a window is its main token, for windows with a main token (over half of the ink).
    `layers`: each token's mean feature is taken from half of the source texts, and inked positions of the other half are
    given the token with the nearest mean. The same simple reader is used after every layer, so layers can be compared.
    """
    hits, seen, sums, counts, held = [], sorted({l['row']['source'] for l in lines}), {}, {}, []
    fit = set(seen[::2])
    for line in lines:
        layers, truth = layer_outputs(encoder, line['image']), line['tokens'].argmax(1)
        share, main = line['window'].max(1)
        for w in torch.nonzero(share > .5).flatten().tolist():
            hits.append(int(read_window(encoder, layers, line, codebook, w)['cosine'].argmax()) == int(main[w]))
        ink = line['valid']
        features = {k: v[ink] for k, v in layers.items()}
        if line['row']['source'] not in fit:
            held.append((features, truth[ink]))
            continue
        for k, v in features.items():
            sums.setdefault(k, torch.zeros(len(codebook), v.shape[1])).index_add_(0, truth[ink], v)
            counts.setdefault(k, torch.zeros(len(codebook))).index_add_(0, truth[ink], torch.ones(int(ink.sum())))
    result = {}
    for k in sums:
        known, center = counts[k] > 0, sums[k].sum(0) / counts[k].sum()
        means = F.normalize(sums[k] / counts[k].clamp_min(1)[:, None] - center, dim=1)
        right = [((F.normalize(f[k] - center, dim=1) @ means.T).masked_fill(~known, -2).argmax(1) == t) for f, t in held]
        result[k] = float(torch.cat(right).float().mean())
    truth = torch.cat([t for _, t in held])
    return dict(windows=float(np.mean(hits)), window_count=len(hits), layers=result,
                most_frequent=float(truth.bincount().max() / len(truth)))


@torch.no_grad()
def window_test(encoders, codebook, root, rows, device='cpu', batch=32):
    """{model: table} with a row for every window in which one token owns over half of the ink, read as in `read_window`.

    `place` is the position of the true token among all tokens ordered by cosine, 1 when it is recognized.
    """
    result, codebook = {name: [] for name in encoders}, codebook.to(device)
    for encoder in encoders.values():
        encoder.to(device)
    geometry = next(iter(encoders.values())).geometry
    positions = torch.stack([window_positions(next(iter(encoders.values())), w) for w in range(len(geometry.starts))])
    with ThreadPoolExecutor(4) as readers:      # every file is read once for all models
        for start in range(0, len(rows), batch):
            part = rows[start:start + batch]
            lines = list(readers.map(lambda row: load_line(root, row), part))
            images, valid, window = (torch.stack([l[k] for l in lines]) for k in ('image', 'valid', 'window'))
            share, truth = window.max(2)
            line, number = torch.nonzero((share > .5) & valid[:, positions].any(2), as_tuple=True)
            ink, true = valid[line[:, None], positions[number]].float(), truth[line, number]
            weight = (ink / ink.sum(1, keepdim=True)).to(device)
            owners = [part[k] for k in line.tolist()]
            known = dict(uid=[r['uid'] for r in owners], source=[r['source'] for r in owners],
                         font=[r['font_name'].split('-')[0] for r in owners], window=number.numpy(),
                         share=share[line, number].numpy(), truth=true.numpy())
            images, at = images.to(device), (line[:, None].to(device), positions[number].to(device))
            for name, encoder in encoders.items():
                pooled = (encoder(images)[at] * weight[..., None]).sum(1)
                cosine = F.normalize(encoder.projection(pooled), dim=1) @ codebook.T
                true_cosine, best = cosine.gather(1, true[:, None].to(device)), cosine.max(1)
                result[name].append(pd.DataFrame(dict(
                    known, read=best.indices.cpu().numpy(), place=1 + (cosine > true_cosine).sum(1).cpu().numpy(),
                    best_cosine=best.values.cpu().numpy(), true_cosine=true_cosine[:, 0].cpu().numpy())))
    for encoder in encoders.values():
        encoder.to('cpu')
    return {name: pd.concat(tables, ignore_index=True) for name, tables in result.items()}


def text_interval(values, texts, repeats=2000, seed=0):
    """Mean with a 95% bootstrap interval that redraws whole source texts.

    Windows of one text overlap and the text appears once per font, so single windows are not independent.
    """
    groups = pd.DataFrame(dict(value=np.asarray(values, float), text=np.asarray(texts))).groupby('text').value.agg(['sum', 'count'])
    total, count = groups['sum'].to_numpy(), groups['count'].to_numpy()
    drawn = np.random.default_rng(seed).integers(0, len(groups), (repeats, len(groups)))
    return total.sum() / count.sum(), *np.percentile(total[drawn].sum(1) / count[drawn].sum(1), (2.5, 97.5))


def _runs(values):
    """(value, start, stop) of equal neighbours."""
    edges = [0, *(np.flatnonzero(np.diff(values)) + 1), len(values)]
    return [(int(values[a]), a, b) for a, b in zip(edges, edges[1:])]


def plot_readings(encoder, line, windows, readings, names, title=''):
    """The line with its windows, then each window with the true and the read token at every position."""
    import matplotlib.pyplot as plt
    c, tab = encoder.config, plt.get_cmap('tab10')
    figure = plt.figure(figsize=(14, 6.6), layout='constrained')
    top, bottom = figure.subfigures(2, 1, height_ratios=(1, 2.7))
    ax = top.subplots()
    ax.imshow(line['image'][0], cmap='gray', aspect='auto', extent=(0, c.image_width, c.image_height, 0))
    for n, w in enumerate(windows):
        x = window_start(encoder, w)
        ax.axvspan(x, x + c.window_width, color=tab(n), alpha=.3, lw=0)
        ax.text(x + c.window_width / 2, -4, str(w), ha='center', fontsize=10, color=INK)
    ax.set(xticks=[], yticks=[]); ax.set_title(title + '\n', fontsize=10)
    label = lambda k: arabic_label(names[k])
    axes = bottom.subplots(2, 2 * len(windows), height_ratios=(3.2, 1), squeeze=False)
    for n, (w, reading) in enumerate(zip(windows, readings)):
        picture, strip, bars = axes[0, 2 * n], axes[1, 2 * n], axes[0, 2 * n + 1]
        axes[1, 2 * n + 1].axis('off')
        x, main = window_start(encoder, w), int(line['window'][w].argmax())
        best = reading['cosine'].topk(4)
        guess = int(best.indices[0])
        picture.imshow(line['image'][0, :, x:x + c.window_width], cmap='gray', aspect='auto')
        picture.set(xticks=[], yticks=[]); picture.set_title(f'window {w}\ntrue token: {label(main)}', fontsize=11)
        for side in picture.spines.values():
            side.set(visible=True, color=tab(n), lw=2)
        for y, key in enumerate(('truth', 'positions')):
            for k, a, b in _runs(reading[key].numpy()):
                if k < 0:
                    continue
                right = key == 'truth' or bool((reading['truth'][a:b] == k).float().mean() > .5)
                strip.barh(y, b - a, left=a, height=.8, color='#dcdcdc' if key == 'truth' else RIGHT if right else WRONG,
                           alpha=1 if key == 'truth' else .35, ec='white', lw=1.5)
                strip.text((a + b) / 2, y, label(k), ha='center', va='center', fontsize=9, color=INK)
        strip.set(xlim=(0, len(reading['truth'])), ylim=(1.5, -.5), xticks=[], yticks=[0, 1])
        strip.set_yticklabels(['true', 'read'], fontsize=9)
        colors = [RIGHT if int(k) == main else '#b5b5b5' for k in best.indices]
        bars.barh(range(4), best.values, color=colors, height=.6)
        for y, value in enumerate(best.values):
            bars.text(max(float(value), 0) + .03, y, f'{value:.2f}', va='center', fontsize=9, color=INK)
        bars.set(ylim=(3.5, -.5), xlim=(0, 1.2), xticks=[0, .5, 1], yticks=range(4), xlabel='cosine')
        bars.set_yticklabels([label(int(k)) for k in best.indices], fontsize=12, color=INK)
        bars.set_title(f"model reads: {label(guess)}\n{'correct' if guess == main else 'wrong'}", fontsize=11)
    return figure


def plot_window_layers(encoder, line, window, layers, reading, codebook, names):
    """Feature maps of one window after every layer for several models, and the final vectors beside the token vectors.

    `layers` and `reading` are {model: ...}. Every map has its own gray scale; the number above is its standard deviation.
    """
    import matplotlib.pyplot as plt
    c, p, x = encoder.config, window_positions(encoder, window), window_start(encoder, window)
    steps = [k for k in next(iter(layers.values())) if k != 'Final 128D']
    main = int(line['window'][window].argmax())
    figure = plt.figure(figsize=(14, 1.55 * len(steps) + 2.6), layout='constrained')
    maps, vectors = figure.subfigures(2, 1, height_ratios=(1.55 * len(steps), 2.3))
    for part, (model, output) in zip(np.atleast_1d(maps.subfigures(1, len(layers), wspace=.03)), layers.items()):
        guess = int(reading[model]['cosine'].argmax())
        part.suptitle(f"{model}: reads {arabic_label(names[guess])}, {'correct' if guess == main else 'wrong'}", fontsize=11)
        axes = part.subplots(len(steps), c.cnn_channels + 1, squeeze=False)
        for row, step in zip(axes, steps):
            row[0].imshow(line['image'][0, :, x:x + c.window_width], cmap='gray', aspect='auto')
            row[0].set_ylabel(step, fontsize=9)
            for ax, values in zip(row[1:], output[step][p].T.unflatten(0, (c.cnn_channels, -1)).numpy()):
                low, high = np.percentile(values, (1, 99))
                ax.imshow(values, cmap='gray', aspect='auto', vmin=low, vmax=max(high, low + 1e-6))
                ax.set_title(f'{values.std():.2f}', fontsize=7, loc='center', pad=2)
            for ax in row:
                ax.set(xticks=[], yticks=[])
        for n, ax in enumerate(axes[-1]):
            ax.set_xlabel('input' if n == 0 else f'ch {n - 1}', fontsize=8)
    rows = {f'token {arabic_label(names[main])}': codebook[main]}
    rows |= {f"{m} (cosine {float(r['cosine'][main]):.2f})": r['vector'] for m, r in reading.items()}
    limit = float(torch.stack(list(rows.values())).abs().quantile(.99))
    ax = vectors.subplots()
    shown = ax.imshow(torch.stack(list(rows.values())), cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto', interpolation='nearest')
    ax.set_yticks(range(len(rows)), list(rows), fontsize=9); ax.set_xticks([])
    ax.set(xlabel='128 dimensions', title='Final 128D vector of the window, and the vector of the true token, which it should approach')
    vectors.colorbar(shown, ax=ax, pad=.01)
    figure.suptitle(f'Window {window}, true token {arabic_label(names[main])}', x=.01, ha='left', fontsize=12)
    return figure
