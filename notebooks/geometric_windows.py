"""Which token does each of the geometry-experiment models give every synthetic window?

Two ways of mapping, both on unseen validation lines and for windows in which one token owns over half of the ink:

read      no transcript: the window's pooled vector takes the nearest of all 126 codebook tokens.
align     with the transcript: its tokens are placed in order on the line (Viterbi on the model's probabilities),
          and a window takes the token occurrence that covers most of its ink.

Windows are numbered in reading order, so 0 is the rightmost.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from notebooks.spatial_bpe_visuals import INK, arabic_label
from notebooks.synthetic_windows import RIGHT, WRONG, text_interval, window_positions, window_start
from scripts.geometric_features.data import Lines
from scripts.geometric_features.dtw_align import viterbi
from scripts.geometric_features.generate import OUTPUT as FEATURES
from scripts.geometric_features.train import EXPERIMENTS, WEIGHTS
from scripts.synthetic_ground_truth.labels import DATA, ROOT, TEXT
from scripts.synthetic_ground_truth.train import verified_rows
from spatial_bpe.text import FrozenBPETargets
from spatial_bpe.train import load_checkpoint

RUNS = ('G0_gray_ce', 'G1_gray_dtw', 'G2_geometry8_ce', 'G3_geometry8_dtw',
        'G1_gray_dtw_prior30', 'G3_geometry8_dtw_prior30')
RESULT_DIR = ROOT / 'Results' / 'geometric_features' / 'window_mapping'
METHODS = {'read': 'read (no transcript)', 'align': 'align (with transcript)'}


def input_mode(run):
    return EXPERIMENTS[run.removesuffix('_prior30')][0]


def load_run(run, device):
    encoder, _, saved = load_checkpoint(WEIGHTS / run / 'checkpoint_best.pt', device)
    return encoder.eval(), saved


def token_names():
    return FrozenBPETargets.load(TEXT).content_tokens


def validation_rows(limit=0):
    """Every unseen line; `limit` > 0 takes evenly spaced ones, for a quick check."""
    rows = [r for r in verified_rows(DATA) if r['split'] == 'val']
    if limit:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, min(limit, len(rows))).astype(int)]
    return rows


def history(run):
    table = [json.loads(x) for x in (WEIGHTS / run / 'metrics.jsonl').read_text().splitlines()]
    return pd.DataFrame([dict(epoch=r['epoch'], val_loss=r['val']['loss'], top1=r['val']['accuracy'],
                              localization=r['val']['localization_accuracy'],
                              different_token_similarity=r['val']['different_token_similarity']) for r in table])


def plot_history(table, run):
    figure, axes = plt.subplots(1, 3, figsize=(14, 3.2), layout='constrained')
    for ax, columns, title in zip(axes, (['val_loss'], ['top1', 'localization'], ['different_token_similarity']),
                                  ('validation loss', 'validation accuracy', 'similarity of different tokens (1 = collapsed)')):
        for c in columns:
            ax.plot(table.epoch, table[c], label=c)
        ax.set(title=title, xlabel='epoch'), ax.grid(alpha=.3)
        if len(columns) > 1:
            ax.legend()
    figure.suptitle(run)
    return figure


@torch.no_grad()
def map_line(encoder, codebook, item, contextual):
    """Both mappings of one line. `contextual` is the encoder's output [512, D]; `item` a `Lines` item on the CPU."""
    z = F.normalize(encoder.projection(contextual), dim=-1)
    cosine = z @ codebook.T
    n = int(item['tokens'])
    valid = item['column_valid'].numpy()
    where = np.nonzero(valid)[0]
    path = np.full(len(valid), -1)
    uniform = np.full(len(valid), -1)
    if len(where) >= n:
        log_p = (cosine / encoder.config.temperature).log_softmax(-1).double().cpu().numpy()
        path[where] = viterbi(-log_p[where][:, item['rows'][:n].numpy()])
        uniform[where] = np.arange(len(where)) * n // len(where)      # no model: equal length for every token
    with np.load(DATA / 'targets' / f"{item['uid']}.npz") as t:
        window_occ, window_vocab, window_valid = t['window_occ'], t['window_vocab'], t['window_valid']
    mass = item['column_mass'].numpy()
    result = []
    for w in np.nonzero(window_valid)[0]:
        share = window_occ[w].max() / max(window_occ[w].sum(), 1e-9)
        p = window_positions(encoder, int(w)).numpy()
        ink = p[valid[p]]
        if share <= .5 or window_vocab[w].max() <= .5 or not len(ink):
            continue
        vector = F.normalize(encoder.projection(contextual[torch.as_tensor(ink, device=contextual.device)].mean(0)), dim=0)
        scores = codebook @ vector
        true_id = int(window_vocab[w].argmax())

        def placed(assignment):
            votes = np.bincount(assignment[ink][assignment[ink] >= 0], weights=mass[ink][assignment[ink] >= 0], minlength=n)
            return int(votes.argmax()) if votes.sum() else -1

        result.append(dict(window=int(w), true_occurrence=int(window_occ[w].argmax()), true_id=true_id,
                           tokens_in_window=int((window_occ[w] > 0).sum()), share=float(share),
                           read_id=int(scores.argmax()), read_place=int(1 + (scores > scores[true_id]).sum()),
                           true_cosine=float(scores[true_id]), aligned_occurrence=placed(path),
                           uniform_occurrence=placed(uniform)))
    return result


class NamedLines(Lines):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        item['uid'] = self.rows[index]['uid']
        return item


@torch.no_grad()
def evaluate(run, rows, device, batch_size=16, workers=4):
    """One row per window; also saved to RESULT_DIR for the comparison notebook."""
    encoder, _ = load_run(run, device)
    codebook = FrozenBPETargets.load(TEXT).codebook.to(device)
    data = NamedLines(DATA, FEATURES, rows, input_mode(run))
    by_uid = {r['uid']: r for r in rows}
    result = []
    for batch in DataLoader(data, batch_size=batch_size, num_workers=workers):
        contextual = encoder(batch['image'].to(device)).float()
        for i, uid in enumerate(batch['uid']):
            item = {k: v[i] for k, v in batch.items()}
            item['uid'] = uid
            row = by_uid[uid]
            for window in map_line(encoder, codebook, item, contextual[i]):
                true_id = row['rows'][window['true_occurrence']]
                result.append(dict(uid=uid, source=row['source'], font=row['font_name'].split('-')[0],
                                   letters=len(row['tokens'][window['true_occurrence']]),
                                   aligned_id=-1 if window['aligned_occurrence'] < 0 else row['rows'][window['aligned_occurrence']],
                                   occurrence_id=true_id, **window))
    table = pd.DataFrame(result)
    table['read'] = table.read_id == table.true_id
    table['read_top3'] = table.read_place <= 3
    table['read_top5'] = table.read_place <= 5
    table['align'] = table.aligned_occurrence == table.true_occurrence
    table['uniform'] = table.uniform_occurrence == table.true_occurrence
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULT_DIR / f'{run}.csv.gz', index=False)
    return table


def summary(table):
    """Share of windows mapped to the right token, with 95% intervals that redraw whole texts."""
    out = []
    for column, name in (('read', METHODS['read']), ('read_top3', 'read: in the best 3'),
                         ('read_top5', 'read: in the best 5'), ('align', METHODS['align'])):
        mean, low, high = text_interval(table[column], table.source)
        out.append(dict(mapping=name, correct=mean, low=low, high=high))
    frequent = table.true_id.value_counts(normalize=True).iloc[0]
    out.append(dict(mapping='baseline: always the most frequent token', correct=frequent))
    mean, low, high = text_interval(table['uniform'], table.source)
    out.append(dict(mapping='baseline: transcript split evenly, no model', correct=mean, low=low, high=high))
    return pd.DataFrame(out).set_index('mapping')


def breakdown(table):
    parts = {'all windows': table,
             **{f'font {f}': t for f, t in table.groupby('font')},
             'one token in the window': table[table.tokens_in_window == 1],
             'several tokens in the window': table[table.tokens_in_window > 1],
             'main token has 1 letter': table[table.letters == 1],
             'main token has 2+ letters': table[table.letters > 1]}
    return pd.DataFrame({name: dict(windows=len(t), read=t['read'].mean(), align=t['align'].mean())
                         for name, t in parts.items()}).T.astype({'windows': int})


def per_token(table, names, fewest=50):
    """Best and worst tokens with at least `fewest` windows."""
    t = table.groupby('true_id').agg(windows=('read', 'size'), read=('read', 'mean'), align=('align', 'mean'))
    t = t[t.windows >= fewest].sort_values('read', ascending=False)
    t.index = [names[i] for i in t.index]
    return t


def confusions(table, names, count=15):
    wrong = table[~table['read']]
    t = wrong.groupby(['true_id', 'read_id']).size().nlargest(count)
    return pd.DataFrame([dict(true=names[a], read_as=names[b], windows=int(n),
                              share_of_true=n / (table.true_id == a).sum()) for (a, b), n in t.items()])


def example_rows(rows, count=3):
    """Evenly spaced lines in different fonts, chosen without looking at any model."""
    picked = [rows[i] for i in np.linspace(0, len(rows) - 1, count + 2)[1:-1].astype(int)]
    by_source_font = {(r['source'], r['font']): r for r in rows}
    return [by_source_font.get((r['source'], i % 5), r) for i, r in enumerate(picked)]


def _picture(uid):
    return np.array(Image.open(DATA / 'images' / f'{uid}.png'))


def plot_mapping(encoder, table, row, names, method='read', title=''):
    """The line, and under every clear window the token the model gives it (green right, red wrong)."""
    part = table[table.uid == row['uid']].sort_values('window')
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(18, 4.2), height_ratios=(2.2, 1.3), sharex=True, layout='constrained')
    top.imshow(_picture(row['uid']), cmap='gray', aspect='auto', extent=(0, 1024, 128, 0))
    top.set(yticks=[]), top.set_title(f"{title}  |  {METHODS[method]}  |  {part[method].mean():.0%} of {len(part)} windows right", fontsize=11)
    for n, (_, w) in enumerate(part.iterrows()):
        x = window_start(encoder, int(w.window)) + encoder.config.window_width / 2
        true = arabic_label(names[int(w.true_id)])
        k = int(w.read_id if method == 'read' else w.aligned_id)
        guess = arabic_label(names[k]) if k >= 0 else '-'
        y = n % 2                                     # two levels, neighbouring windows are 16 pixels apart
        bottom.text(x, .12 + .16 * y, true, ha='center', va='center', fontsize=10, color=INK)
        bottom.text(x, .62 + .16 * y, guess, ha='center', va='center', fontsize=10, color=RIGHT if w[method] else WRONG,
                    fontweight='bold')
    bottom.set(ylim=(1, 0), yticks=[.2, .7], yticklabels=['true', 'model'], xlim=(0, 1024))
    return figure


@torch.no_grad()
def plot_alignment(run, encoder, row, names, device):
    """Probability of every transcript token along the line, the forced path (red) and the true extents (white)."""
    item = NamedLines(DATA, FEATURES, [row], input_mode(run))[0]
    codebook = FrozenBPETargets.load(TEXT).codebook.to(device)
    z = F.normalize(encoder.projection(encoder(item['image'][None].to(device))[0].float()), dim=-1)
    log_p = (z @ codebook.T / encoder.config.temperature).log_softmax(-1).double().cpu().numpy()
    n = int(item['tokens'])
    where = np.nonzero(item['column_valid'].numpy())[0]
    path = viterbi(-log_p[where][:, item['rows'][:n].numpy()])
    truth = item['column_occ'][:, :n].numpy()[where]
    figure, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True, layout='constrained')
    axes[0].imshow(truth.T, aspect='auto', cmap='viridis', vmin=0, vmax=1)
    axes[0].set_title('truth: which token each inked position belongs to (reading order, left = start of the line)')
    axes[1].imshow(np.exp(log_p[where][:, item['rows'][:n].numpy()]).T, aspect='auto', cmap='viridis')
    axes[1].plot(np.arange(len(where)), path, 'r.', ms=3), axes[1].set_title(f'{run}: probability, and the forced alignment in red')
    for ax in axes:
        ax.set_yticks(range(n), [arabic_label(t) for t in row['tokens']], fontsize=7)
    return figure


def load_saved(runs=RUNS):
    return {run: pd.read_csv(RESULT_DIR / f'{run}.csv.gz') for run in runs}


def paired_difference(a, b, column):
    """Mean of a - b over the same windows, with a 95% interval that redraws whole texts."""
    both = a.merge(b[['uid', 'window', column]], on=['uid', 'window'], suffixes=('', '_b'), validate='one_to_one')
    return text_interval(both[column].astype(float) - both[f'{column}_b'].astype(float), both.source)
