"""Build one-checkpoint notebooks for the six preprocessing ablations."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / 'notebooks/evaluation'
PREVIEW = '''# Preprocessing uses the checkpoint's saved mode and the same prepare_image() as training.
from collections import Counter
import matplotlib.patches as patches
c = session.config
print('Mode:', c.preprocessing_mode, 'fixed height:', c.image_height,
      'window width/stride:', c.window_width, c.window_stride)
seen = set()
for record in session.view.records:
    book = record['book_id']
    if book in seen: continue
    seen.add(book)
    side = record['sides'][0]
    original = Image.open(side['image']).convert('L')
    processed, tensor, geo = prepare_image(
        side['image'], (c.image_height, c.image_width), c.grayscale,
        c.crop, side.get('bbox'), False, c.binarize,
        preserve_aspect_ratio=c.preserve_aspect_ratio,
        window_width=c.window_width, window_stride=c.window_stride,
        foreground_threshold=c.space_foreground_threshold,
        original_image_size=c.original_image_size)
    x0, y0, x1, y1 = geo['crop']
    source_ratio = (x1-x0)/(y1-y0)
    processed_ratio = geo['real_width']/geo['model_size'][1]
    print(book, 'source:', original.size, 'crop:', geo['crop'],
          'processed:', processed.size, 'real width:', geo['real_width'],
          'aspect-ratio error:', round(processed_ratio/source_ratio-1, 5),
          'valid windows:', geo['valid_windows'],
          'artificial pixel columns:', geo['artificial_pixel_columns'])
    fig, axes = plt.subplots(2, 1, figsize=(15, 4))
    axes[0].imshow(original, cmap='gray'); axes[0].set_title('Original line')
    axes[1].imshow(processed, cmap='gray'); axes[1].set_title('Processed line and window starts')
    starts = geo['window_starts'] or list(range(0, processed.width-c.window_width+1,c.window_stride))
    for start in starts:
        axes[1].axvline(start, color='tab:orange', alpha=.25, lw=.7)
    axes[1].axvline(geo['real_width'], color='red', lw=1.5, label='real-pixel boundary')
    axes[1].legend(loc='upper right')
    display(fig); plt.close(fig)
    if geo['space_confidence'] is not None:
        confidence=np.asarray(geo['space_confidence'])
        ink=np.asarray(geo['font_ink_pixels'])
        print('real windows:', len(confidence), 'high blank-confidence:',
              int((confidence >= c.font_blank_confidence).sum()),
              'low ink:', int((ink < c.font_min_ink_pixels).sum()))
    if len(seen) >= 2: break
'''


def main():
    for mode in ('p0', 'p1', 'p2'):
        for architecture in ('e7', 'g1'):
            run = f'preproc_{mode}_{architecture}_depth1_v2'
            template = FOLDER / f'evaluation_{"E7" if architecture == "e7" else "G1"}_depth1.ipynb'
            notebook = json.loads(template.read_text())
            notebook['cells'][0]['source'] = [
                f'# {mode.upper()}–{architecture.upper()} depth 1 — single-checkpoint evaluation\n',
                f'\nThis notebook loads only `{run}` and replays its saved preprocessing and split.\n']
            config = ''.join(notebook['cells'][1]['source'])
            config = config.replace(f"RUN_NAME = '{architecture}_depth1'", f"RUN_NAME = '{run}'")
            if architecture == 'e7':
                config = config.replace("RUN_NAME = 'e7_disentangled_depth1'", f"RUN_NAME = '{run}'")
            config = config.replace("ROOT / 'notebooks/evaluation/validation_pair_manifest.json'",
                                    "ROOT / 'notebooks/evaluation/preprocessing_validation_pair_manifest.json'")
            notebook['cells'][1]['source'] = config.splitlines(keepends=True)
            notebook['cells'][4:4] = [
                dict(cell_type='markdown', metadata={}, id=f'preprocess-heading-{mode}-{architecture}',
                     source=['## Preprocessing geometry and masks\n']),
                dict(cell_type='code', metadata={}, id=f'preprocess-preview-{mode}-{architecture}',
                     execution_count=None, outputs=[], source=PREVIEW.splitlines(keepends=True))]
            notebook['cells'][6:6] = [dict(cell_type='code', metadata={},
                id=f'preprocess-matcher-provenance-{mode}-{architecture}',
                execution_count=None, outputs=[], source=[
                    "RESULT_DIR.mkdir(parents=True, exist_ok=True)\n",
                    "(RESULT_DIR/'matcher_settings.json').write_text(json.dumps(\n",
                    "    resolved_match_settings(session.settings), sort_keys=True, indent=2, default=str))\n",
                    "print('Saved common matcher settings:', RESULT_DIR/'matcher_settings.json')\n"])]
            for cell in notebook['cells']:
                if cell['cell_type'] == 'code':
                    cell['execution_count'], cell['outputs'] = None, []
            (FOLDER / f'evaluation_{run}.ipynb').write_text(
                json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')

    runs = [f'preproc_{mode}_{architecture}_depth1_v2'
            for mode in ('p0','p1','p2') for architecture in ('e7','g1')]
    code = '''from pathlib import Path
import json, hashlib
import pandas as pd
from IPython.display import display
ROOT=Path.cwd().resolve()
while not (ROOT/'train.py').exists() and ROOT!=ROOT.parent: ROOT=ROOT.parent
RUNS=__RUNS__
rows=[]
for run in RUNS:
    checkpoint=ROOT/'Weights'/run/'checkpoint_best.pt'
    result_dir=ROOT/'Results/Evaluation'/run
    result=result_dir/'summary.json'
    if not checkpoint.is_file() or not result.is_file():
        rows.append(dict(run=run,status='checkpoint or evaluation pending'))
        continue
    import torch
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    metrics=json.loads(result.read_text())
    settings_file=result_dir/'matcher_settings.json'
    pairs_file=result_dir/'pair_metrics.csv'
    settings=(json.dumps(json.loads(settings_file.read_text()),sort_keys=True)
              if settings_file.is_file() else None)
    pair_ids=(tuple(sorted(pd.read_csv(pairs_file).sample_id.astype(str)))
              if pairs_file.is_file() else None)
    rows.append(dict(run=run,status='evaluated',mode=saved['config'].get('preprocessing_mode'),
                     split_sha256=saved.get('split_manifest_sha256'),
                     matcher_settings=settings, pair_ids=pair_ids,
                     best_validation_loss=saved.get('best_val'),
                     positive_IoU=metrics.get('positive_IoU'),
                     positive_Dice=metrics.get('positive_Dice'),
                     verified_negative_FPR=metrics.get('verified_negative_FPR')))
table=pd.DataFrame(rows);display(table)
ready=table[table.status=='evaluated']
if len(ready)>1 and ready.split_sha256.nunique()!=1:
    raise ValueError('Runs used different split manifests; comparison is invalid')
if len(ready)>1 and (ready.matcher_settings.isna().any() or ready.matcher_settings.nunique()!=1):
    raise ValueError('Runs used different or unrecorded matcher settings')
if len(ready)>1 and (ready.pair_ids.isna().any() or len(set(ready.pair_ids))!=1):
    raise ValueError('Runs evaluated different or unrecorded pair IDs')
print('Mask scores remain unavailable unless individual notebooks have reviewed annotations.')
'''.replace('__RUNS__', repr(runs))
    comparison = dict(nbformat=4, nbformat_minor=5,
        metadata={'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'}},
        cells=[dict(cell_type='markdown',metadata={},id='preprocessing-comparison-title',
                    source=['# P0/P1/P2 preprocessing comparison\n',
                            '\nCompare only completed, individually evaluated checkpoints on the same reviewed pairs.\n']),
               dict(cell_type='code',metadata={},id='preprocessing-comparison-table',
                    execution_count=None,outputs=[],source=code.splitlines(keepends=True))])
    (FOLDER/'comparison_preprocessing_P0_P2.ipynb').write_text(
        json.dumps(comparison, ensure_ascii=False, indent=1)+'\n')


if __name__ == '__main__':
    main()
