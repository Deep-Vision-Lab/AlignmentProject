"""Writes the window-mapping notebooks of the geometry experiment.

    python notebooks/build_geometric_notebooks.py              # writes them without outputs
    python notebooks/build_geometric_notebooks.py --execute    # writes and runs them (needs the weights and data)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parent / 'evaluation'
RUNS = {  # run: (what it is, synthetic training)
    'G0_gray_ce': 'grayscale image, soft cross entropy',
    'G1_gray_dtw': 'grayscale image, Soft-DTW with the default settings',
    'G2_geometry8_ce': 'eight geometry channels, soft cross entropy',
    'G3_geometry8_dtw': 'eight geometry channels, Soft-DTW with the default settings',
    'G1_gray_dtw_prior30': 'grayscale image, Soft-DTW with diagonal position prior 30 (extra run)',
    'G3_geometry8_dtw_prior30': 'eight geometry channels, Soft-DTW with diagonal position prior 30 (extra run)',
}

SETUP = '''import os, sys
from pathlib import Path
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'spatial_bpe').is_dir())
sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import pandas as pd
import torch
from IPython.display import display
from notebooks.geometric_windows import *

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cpu':
    torch.backends.mkldnn.enabled = False
LINES = int(os.environ.get('GEO_LINES', 0))      # 0 = every validation line
rows = validation_rows(LINES)
names = token_names()
print(f"{len(rows)} unseen lines, {len({r['source'] for r in rows})} texts | device: {device}")'''

METHOD = '''**What is measured.** Every window of every validation line (new texts, the training fonts) in which one token owns over half of the ink.

- **read**: no transcript. The window takes the nearest of all 126 tokens.
- **align**: the transcript is known. Its tokens are placed in order on the line, and the window takes the one covering most of its ink. This is the mapping of tokens to windows.

Two baselines use no model: always answering the most frequent token, and splitting the transcript evenly over the line.
The weights are the epoch with the lowest loss on these same validation lines. Nothing here is about real manuscripts.'''


def run_cells(run, description):
    return [
        ('markdown', f'# {run}: mapping tokens to synthetic windows\n\n{description.capitalize()}.\n\n{METHOD}'),
        ('code', SETUP + f"\nRUN = '{run}'"),
        ('markdown', '## Training'),
        ('code', "encoder, saved = load_run(RUN, device)\nprint(f\"weights: Weights/geometric_features/{RUN}/checkpoint_best.pt, epoch {saved['epoch']}\")\n"
                 'curves = history(RUN)\nplot_history(curves, RUN); plt.show()\ndisplay(curves.tail(3).round(3))'),
        ('markdown', '## How many windows get the right token?'),
        ('code', 'table = evaluate(RUN, rows, device)\nprint(f"{len(table)} windows of {table.uid.nunique()} lines")\ndisplay(summary(table).round(3))'),
        ('markdown', '## By font, and by what the window holds'),
        ('code', 'display(breakdown(table).round(3))'),
        ('markdown', '## Which tokens work, and which are confused?\n\nTokens with at least 50 windows; the ten best and ten worst by reading.'),
        ('code', 'tokens = per_token(table, names, fewest=min(50, max(1, len(table) // 200)))\n'
                 'display(pd.concat([tokens.head(10), tokens.tail(10)]).round(3))\ndisplay(confusions(table, names).round(3))'),
        ('markdown', '## Example lines\n\nWindows run from right to left. Above: the true token; below: the model\'s. Green is right, red wrong. '
                     'The three lines were picked by position in the list, not by result.'),
        ('code', "examples = example_rows(rows)\nfor row in examples:\n    for method in METHODS:\n"
                 "        plot_mapping(encoder, table, row, names, method, f\"{row['uid']} ({row['font_name'].split('-')[0]})\"); plt.show()"),
        ('markdown', '## The alignment itself\n\nA good model gives a bright diagonal staircase that follows the truth. '
                     'A collapsed one puts a few tokens over most of the line.'),
        ('code', 'for row in examples[:2]:\n    plot_alignment(RUN, encoder, row, names, device); plt.show()'),
    ]


def comparison_cells():
    return [
        ('markdown', f'# Which model maps tokens to synthetic windows best?\n\nAll six weights of the geometry experiment on the same windows. '
                     f'Run the six `geometric_<run>.ipynb` notebooks first; this one reads their saved results.\n\n{METHOD}'),
        ('code', SETUP + '\ntables = load_saved()'),
        ('code', "ranking = pd.DataFrame({run: {'read': t['read'].mean(), 'read: best 3': t.read_top3.mean(), 'read: best 5': t.read_top5.mean(),\n"
                 "                              'align': t['align'].mean()} for run, t in tables.items()}).T.sort_values('align', ascending=False)\n"
                 "first = next(iter(tables.values()))\n"
                 "ranking.loc['baseline (no model)'] = [first.true_id.value_counts(normalize=True).iloc[0], None, None, first['uniform'].mean()]\n"
                 'display(ranking.round(3))'),
        ('code', "ax = ranking[['read', 'align']].plot.barh(figsize=(11, 5), xlim=(0, 1), color=['#2a78d6', '#eb6834'])\n"
                 "ax.invert_yaxis(); ax.set(title='share of windows given the right token', xlabel=''); ax.grid(axis='x', alpha=.3)\n"
                 'plt.tight_layout(); plt.show()'),
        ('markdown', '## Is the best one really better?\n\nDifference from the best model on the same windows, with a 95% interval that redraws whole texts. '
                     'An interval that excludes zero means the gap is not an accident of which texts were drawn. '
                     'It does not cover a second training seed: there is one per model.'),
        ('code', "gaps = []\nfor method in METHODS:\n    order = sorted(tables, key=lambda r: tables[r][method].mean(), reverse=True)\n"
                 "    for other in order[1:]:\n        mean, low, high = paired_difference(tables[order[0]], tables[other], method)\n"
                 "        gaps.append(dict(mapping=METHODS[method], best=order[0], compared_with=other, difference=mean, low=low, high=high))\n"
                 'display(pd.DataFrame(gaps).round(3))'),
        ('markdown', '## By font and by window content'),
        ('code', "parts = {run: breakdown(t) for run, t in tables.items()}\nfor method in METHODS:\n    print(METHODS[method])\n"
                 '    display(pd.DataFrame({run: p[method] for run, p in parts.items()}).round(3))'),
        ('markdown', '## The same line in every model'),
        ('code', "row = example_rows(rows)[1]\nfor run in ranking.index[:-1]:\n    encoder, _ = load_run(run, device)\n"
                 "    plot_mapping(encoder, tables[run], row, names, 'align', run); plt.show()"),
        ('markdown', '## Answer'),
        ('code', "models = ranking.drop('baseline (no model)')\nfor method in METHODS:\n"
                 "    best = models[method].idxmax()\n    print(f\"{METHODS[method]}: {best}, {models[method].max():.1%} of windows right\")"),
    ]


def notebook(cells):
    built = []
    for number, (kind, source) in enumerate(cells):
        cell = dict(cell_type=kind, id=f'cell-{number}', metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        built.append(cell)
    return dict(cells=built, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(display_name='AlignProj', language='python', name='python3'), language_info=dict(name='python')))


def execute(book, path):
    """Runs the cells in one kernel and stores their outputs. Uses only jupyter_client, which ipykernel installs."""
    import tempfile
    from jupyter_client.manager import KernelManager
    sockets = tempfile.TemporaryDirectory()          # private Unix sockets instead of ports on a shared node
    manager = KernelManager(kernel_name='python3', transport='ipc', ip=f'{sockets.name}/kernel')
    manager.start_kernel(cwd=str(path.parent))
    client = manager.client()
    client.start_channels()
    client.wait_for_ready(timeout=120)
    try:
        for cell in (c for c in book['cells'] if c['cell_type'] == 'code'):
            outputs = []

            def hook(message, outputs=outputs):
                kind, content = message['msg_type'], message['content']
                if kind == 'stream':
                    outputs.append(dict(output_type='stream', name=content['name'], text=content['text']))
                elif kind in ('display_data', 'execute_result'):
                    extra = dict(execution_count=content['execution_count']) if kind == 'execute_result' else {}
                    outputs.append(dict(output_type=kind, data=content['data'], metadata=content['metadata'], **extra))
                elif kind == 'error':
                    outputs.append(dict(output_type='error', **{k: content[k] for k in ('ename', 'evalue', 'traceback')}))

            reply = client.execute_interactive(''.join(cell['source']), output_hook=hook, timeout=3600)
            cell.update(outputs=outputs, execution_count=reply['content'].get('execution_count'))
            path.write_text(json.dumps(book, indent=1, ensure_ascii=False) + '\n')
            if reply['content']['status'] != 'ok':
                raise RuntimeError(f"{path.name}: {reply['content'].get('ename')}: {reply['content'].get('evalue')}")
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--only', nargs='*', help='run names, or "comparison"')
    parser.add_argument('--output', type=Path, default=FOLDER)
    args = parser.parse_args()
    books = {run: (f'geometric_{run}.ipynb', run_cells(run, text)) for run, text in RUNS.items()}
    books['comparison'] = ('comparison_geometric_windows.ipynb', comparison_cells())
    args.output.mkdir(parents=True, exist_ok=True)
    for key, (name, cells) in books.items():
        if args.only and key not in args.only:
            continue
        book, path = notebook(cells), args.output / name
        path.write_text(json.dumps(book, indent=1, ensure_ascii=False) + '\n')
        if args.execute:
            execute(book, path)
        print(path, flush=True)


if __name__ == '__main__':
    main()
