"""Self-attention inside one line: how much every position takes from the positions around it."""
from __future__ import annotations

import numpy as np
import torch

from notebooks.spatial_bpe_visuals import INK, arabic_label
from notebooks.synthetic_windows import window_positions
from spatial_bpe.encoder import columns, extract_windows


@torch.no_grad()
def attention_weights(encoder, image, layer=0):
    """[T,T] weights the model uses for one line, in reading order, averaged over heads. Row = position that looks; rows sum to 1."""
    c = encoder.config
    windows = extract_windows(image[None], c.window_width, c.window_stride)
    features = encoder.cnn(windows.flatten(0, 1)).unflatten(0, windows.shape[:2])
    tokens = encoder.to_reading_order(columns(encoder.reconcile(features)))
    _, details = encoder.transformer(tokens, torch.ones(tokens.shape[:2], dtype=torch.bool), return_diagnostics=True)
    return details[layer]['attention'][0].mean(0)


def reachable(encoder):
    """[T,T] bool: the positions each position is allowed to look at."""
    index = torch.arange(encoder.geometry.length)
    return (index[None] - index[:, None]).abs() <= encoder.config.attention_radius


def attention_summary(encoder, lines):
    """Where the inked positions look, against giving every reachable position the same weight."""
    allowed, rows = reachable(encoder), {'attention': [], 'equal weights': []}
    index = torch.arange(encoder.geometry.length)
    distance = (index[None] - index[:, None]).abs().float()
    for line in lines:
        ink, truth = line['valid'], line['tokens'].argmax(1)
        same = (truth[None] == truth[:, None]) & ink[None]
        for name, weight in (('attention', attention_weights(encoder, line['image'])),
                             ('equal weights', allowed / allowed.sum(1, keepdim=True))):
            shares = [(weight * mask).sum(1) for mask in (same, ~same & ink[None], (~ink)[None].expand_as(same), distance * encoder.geometry.stride)]
            rows[name].append(torch.stack(shares, 1)[ink])
    keys = ('to the same token', 'to other tokens', 'to paper', 'mean distance (pixels)')
    return {name: dict(zip(keys, torch.cat(v).mean(0).tolist())) for name, v in rows.items()}


def plot_attention(encoder, line, windows, names, title=''):
    """The line and the attention every part of it receives; what the centre of each window looks at; the weights as a table."""
    import matplotlib.pyplot as plt
    c, g, reds = encoder.config, encoder.geometry, plt.get_cmap('Reds')
    weight, radius, stride = attention_weights(encoder, line['image']), c.attention_radius, g.stride
    order = slice(None, None, -1) if c.rtl else slice(None)                 # reading order to image order
    physical, ink = weight.numpy()[order, order], line['valid'].numpy()[order]
    truth = line['tokens'].argmax(1)
    figure = plt.figure(figsize=(14, 8.4), layout='constrained')
    top, bottom = figure.subfigures(2, 1, height_ratios=(1, 1.25))
    picture, received = top.subplots(2, 1, sharex=True, height_ratios=(1.5, 1))
    centres = [int(window_positions(encoder, w).float().mean().round()) for w in windows]   # reading order
    places = [g.length - 1 - p if c.rtl else p for p in centres]
    extent = (0, c.image_width, c.image_height, 0)
    picture.imshow(line['image'][0], cmap='gray', aspect='auto', extent=extent)
    for n, at in enumerate(places):
        picture.axvline((at + .5) * stride, color=INK, lw=1, ls=':')
        picture.text((at + .5) * stride, -5, 'ABCDEFGH'[n], ha='center', fontsize=11, color=INK)
    picture.set(yticks=[]); picture.tick_params(bottom=False, labelbottom=False); picture.set_title(title + '\n', fontsize=10)
    received.fill_between(np.arange(g.length + 1) * stride, np.append(physical[ink].sum(0), 0), step='post', color=reds(.7), lw=0)
    received.set(xlim=(0, c.image_width), ylim=(0, None), ylabel='attention received', xlabel='pixels')
    received.set_title('How much each part of the line is looked at by the inked positions', fontsize=10)

    axes, high = bottom.subplots(1, len(windows) + 1), max(float(physical[at].max()) for at in places)
    for n, (ax, p, at) in enumerate(zip(axes, centres, places)):
        ax.imshow(line['image'][0], cmap='gray', aspect='auto', extent=extent)
        near = np.arange(max(0, at - radius), min(g.length, at + radius + 1))
        for k in near:
            ax.axvspan(k * stride, (k + 1) * stride, ymin=66 / (c.image_height + 66), color=reds(.85), alpha=.75 * physical[at, k] / high, lw=0)
        ax.bar((near + .5) * stride, -physical[at, near] / high * 60, width=stride * .8, bottom=c.image_height + 65, color=reds(.75))
        ax.axvline((at + .5) * stride, color=INK, lw=1.2, ls=':')
        ax.set(xlim=((at - radius) * stride, (at + radius + 1) * stride), ylim=(c.image_height + 66, 0), xticks=[], yticks=[])
        token = arabic_label(names[int(truth[p])]) if line['valid'][p] else 'paper'
        ax.set_title(f"{'ABCDEFGH'[n]}: where the dotted position looks (token {token})", fontsize=10)
        ax.set_xlabel(f'attention weights, highest {physical[at].max():.0%}', fontsize=9)
    table = axes[-1]
    table.imshow(weight.numpy(), cmap='Reds', vmin=0, vmax=float(np.percentile(weight[reachable(encoder)], 99.5)), interpolation='antialiased')
    table.set(xlabel='position it looks at', ylabel='position that looks', xticks=(0, 250, 500), yticks=(0, 250, 500))
    table.set_title('All weights: the line against itself', fontsize=10)
    return figure
