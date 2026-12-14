"""Create independent G0-G3 depth notebooks from the single-run evaluator."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
folder = root / 'notebooks/evaluation'
template = json.loads((folder / 'evaluation_E7_depth3.ipynb').read_text())
gate_cell = '''# Per-layer gated-residual trajectories from the checkpoint's saved training history.
rows=[]
for epoch_row in history if 'history' in globals() else []:
    for split in ('train','validation'):
        for gate in epoch_row.get(split,{}).get('residual_layers',[]):
            rows.append(dict(epoch=epoch_row['epoch'], split=split, **gate))
if rows:
    gate_table=pd.DataFrame(rows)
    display(gate_table.tail(2*len(session.model.transformer.layers)))
    for key in ('alpha','beta','alpha_grad_norm','beta_grad_norm','input_norm',
                'attention_update_norm','ffn_update_norm','output_norm'):
        subset=gate_table[gate_table.split=='train']
        for layer,part in subset.groupby('layer'):
            plt.plot(part.epoch,part[key],label=f'layer {layer}')
        plt.title(key);plt.xlabel('epoch');plt.legend();plt.grid(alpha=.2)
        display(plt.gcf());plt.close()
else:
    print('Residual gate history unavailable until this experiment has trained.')
'''
for variant in range(4):
    for depth in (1, 3, 5):
        name = f'g{variant}_depth{depth}'
        notebook = json.loads(json.dumps(template))
        notebook['cells'][0]['source'] = [
            f'# G{variant} depth {depth} — single-checkpoint evaluation\n',
            f'\nThis notebook loads only `{name}` and uses its saved architecture and split.\n']
        config = ''.join(notebook['cells'][1]['source']).replace(
            "RUN_NAME = 'e7_disentangled_depth3'", f"RUN_NAME = '{name}'")
        notebook['cells'][1]['source'] = config.splitlines(keepends=True)
        architecture = ''.join(notebook['cells'][4]['source']).replace(
            "'transformer_heads','attention_mode'", "'transformer_heads','learnable_residual_gates',"
            "'residual_gate_init','adversarial_font_pooling','adversarial_gru_hidden_dim',"
            "'adversarial_gru_layers','attention_mode'")
        notebook['cells'][4]['source'] = architecture.splitlines(keepends=True)
        notebook['cells'][7:7] = [dict(cell_type='markdown', metadata={},
                                      source=['## B — Gated residual trajectories\n']),
                                  dict(cell_type='code', metadata={}, execution_count=None,
                                       outputs=[], source=gate_cell.splitlines(keepends=True))]
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                cell['outputs'] = []
                cell['execution_count'] = None
        (folder / f'evaluation_G{variant}_depth{depth}.ipynb').write_text(
            json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')

comparison = {
    'cells': [
        dict(cell_type='markdown', metadata={}, source=[
            '# G0–G3 comparison on common evaluation samples\n',
            '\nRun the twelve dedicated notebooks first. This notebook reads only their saved '
            'validation summaries and refuses to compare different split or pair manifests. '
            'Missing checkpoints and reviewed annotations remain missing.\n']),
        dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source='''from pathlib import Path
import json
import hashlib
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
ROOT=Path.cwd().resolve()
while not (ROOT/'train.py').exists() and ROOT!=ROOT.parent: ROOT=ROOT.parent
RUNS=[f'g{g}_depth{d}' for g in range(4) for d in (1,3,5)]
rows=[]
for run in RUNS:
    folder=ROOT/'Results/Evaluation'/run
    summary=folder/'summary.json'
    config=folder/'resolved_config.json'
    checkpoint=ROOT/'Weights'/run/'checkpoint_best.pt'
    if not summary.is_file() or not config.is_file():
        rows.append(dict(run=run,status='not yet evaluated',checkpoint_available=checkpoint.is_file()))
        continue
    result=json.loads(summary.read_text()); settings=json.loads(config.read_text())
    manifest=ROOT/'Weights'/run/'split_manifest.json'
    split_hash=(hashlib.sha256(json.dumps(json.loads(manifest.read_text()),sort_keys=True).encode()).hexdigest()
                if manifest.is_file() else None)
    pairs=folder/'pair_metrics.csv'
    pair_ids=(tuple(sorted(pd.read_csv(pairs).sample_id.astype(str))) if pairs.is_file() else None)
    rows.append(dict(run=run,status='evaluated',checkpoint_available=checkpoint.is_file(),
        split=result.get('split'), positive_IoU=result.get('positive_IoU'),
        positive_Dice=result.get('positive_Dice'),
        verified_negative_FPR=result.get('verified_negative_FPR'),
        order_full_margin_fraction=result.get('order_full_margin_fraction'),
        final_layer_effective_rank=result.get('final_layer_effective_rank'),
        independent_font_probe_balanced_accuracy=result.get('independent_font_probe_balanced_accuracy'),
        split_manifest_sha256=split_hash, pair_ids=pair_ids))
table=pd.DataFrame(rows)
display(table)
ready=table[table.status=='evaluated']
if len(ready)>1:
    hashes=ready.split_manifest_sha256.dropna().unique()
    if len(hashes)!=1 or ready.split_manifest_sha256.isna().any():
        raise ValueError('Missing or different saved split identities; comparison is invalid')
    if ready.split.nunique()>1: raise ValueError('Evaluation splits differ')
    if ready.pair_ids.isna().any() or len(set(ready.pair_ids))!=1:
        raise ValueError('Individual notebooks used different evaluation pairs')
    for metric in ('positive_IoU','positive_Dice','verified_negative_FPR',
                   'order_full_margin_fraction','final_layer_effective_rank'):
        values=ready.set_index('run')[metric].dropna()
        if len(values):
            ax=values.plot.bar(title=metric,figsize=(11,3));ax.grid(axis='y',alpha=.2)
            display(ax.figure);plt.close(ax.figure)
else:
    print('Comparison waits for at least two completed, evaluated checkpoints.')
'''.splitlines(keepends=True))],
    'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    'nbformat': 4, 'nbformat_minor': 5}
(folder / 'comparison_G0_G3.ipynb').write_text(
    json.dumps(comparison, ensure_ascii=False, indent=1) + '\n')
