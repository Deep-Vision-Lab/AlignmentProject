"""Explicit P0/P1/P2 geometry and offline launcher contract."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest

from dataset import prepare_image
from evaluate import source_interval
from evaluation_utils import EvaluationSession
from parameters import Config, resolve_preprocessing_mode, validate_objective
from test_evaluation_notebook import evaluation_fixture


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('mode,expected', [
    ('p0', (False, False, False, False)),
    ('p1', (True, True, True, True)),
    ('p2', (True, True, True, False)),
])
def test_explicit_mode_resolves_and_legacy_is_unchanged(mode, expected):
    base = Config()
    assert resolve_preprocessing_mode(base) == base
    value = resolve_preprocessing_mode(Config(preprocessing_mode=mode))
    assert (value.preserve_aspect_ratio, value.variable_width_images,
            value.variable_length_windows, value.original_image_size) == expected
    validate_objective(value)
    with pytest.raises(ValueError, match='must be resolved'):
        validate_objective(Config(preprocessing_mode='p2'))


def test_three_modes_dimensions_and_right_edge(tmp_path):
    original = np.full((23, 79), 255, dtype=np.uint8)
    original[5:19, 2:78] = 0
    path = tmp_path / 'line.png'
    Image.fromarray(original).save(path)
    widths = {}
    for mode in ('p0', 'p1', 'p2'):
        c = resolve_preprocessing_mode(Config(preprocessing_mode=mode))
        _, tensor, geometry = prepare_image(path, (32, 96), crop='none',
            preserve_aspect_ratio=c.preserve_aspect_ratio,
            original_image_size=c.original_image_size,
            window_width=16, window_stride=8)
        widths[mode] = geometry['real_width']
        if mode != 'p0':
            assert geometry['window_starts'][-1] + 16 == geometry['model_size'][0]
            assert source_interval(geometry['valid_windows'] - 1, geometry, 16, 8)[1] == 79
        assert geometry['source_size'] == [79, 23]
        assert tensor.shape[-1] == geometry['model_size'][0]
    assert widths == {'p0': 96, 'p1': 79, 'p2': round(79 * 32 / 23)}


@pytest.mark.parametrize('mode,architecture', [
    (mode, architecture) for mode in ('P0','P1','P2') for architecture in ('E7','G1')])
def test_six_offline_presets_forward_same_split_and_objective(tmp_path, mode, architecture):
    fake = tmp_path / 'bin'; fake.mkdir()
    sbatch = fake / 'sbatch'
    sbatch.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    sbatch.chmod(0o755)
    uname = fake / 'uname'
    uname.write_text('#!/usr/bin/env bash\nprintf "Linux\\n"\n')
    uname.chmod(0o755)
    dataset = tmp_path/'ArabicData2'
    for name in ('Book A','Book B'):
        (dataset/name/'images').mkdir(parents=True)
    env = dict(os.environ, PATH=f'{fake}:{os.environ["PATH"]}',
        RUN_NAME=f'test_{mode.lower()}_{architecture.lower()}',
        OUTPUT_ROOT=str(tmp_path/'weights'), SNAPSHOT_ROOT=str(tmp_path/'snapshots'),
        DATASET_PATH=str(dataset))
    lines = subprocess.run(['bash','scripts/train/run_preprocessing_ablation.sh',mode,architecture],
                           cwd=ROOT, env=env, text=True, capture_output=True, check=True).stdout.splitlines()
    assert '--job-name=' + env['RUN_NAME'] in lines
    assert lines[lines.index('--preprocessing-mode') + 1] == mode.lower()
    frozen = Path(lines[lines.index('--split-manifest') + 1])
    assert frozen.name == 'preprocessing_split.json'
    assert frozen.read_bytes() == (ROOT/'configs/splits/arabicdata2_p3475_p400_preprocessing.json').read_bytes()
    assert '--no-balance-books' in lines
    assert ('--original-image-size' in lines) == (mode == 'P1')
    assert ('--preserve-aspect-ratio' in lines) == (mode != 'P0')
    assert ('--learnable-residual-gates' in lines) == (architecture == 'G1')
    assert lines[lines.index('--negative-count') + 1] == '4'
    assert lines[lines.index('--adversarial-font-pooling') + 1] == 'window'
    assert lines[lines.index('--epochs') + 1] == '20'
    if architecture == 'G1' and mode in {'P1', 'P2'}:
        checkpoint = Path(env['OUTPUT_ROOT']) / env['RUN_NAME'] / 'checkpoint_latest.pt'
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b'synthetic checkpoint for launcher test')
        resume_env = dict(env, RESUME='1', SLURM_EXCLUDE='cs-4090-09')
        resumed = subprocess.run(
            ['bash', 'scripts/train/run_preprocessing_ablation.sh', mode, architecture],
            cwd=ROOT, env=resume_env, text=True, capture_output=True, check=True).stdout.splitlines()
        assert '--split-manifest' not in resumed
        assert resumed[resumed.index('--resume') + 1] == str(checkpoint)
        assert '--exclude=cs-4090-09' in resumed
        assert resumed[resumed.index('--preprocessing-mode') + 1] == mode.lower()


def test_shared_manifest_has_disjoint_membership():
    path = ROOT/'configs/splits/arabicdata2_p3475_p400_preprocessing.json'
    ids = json.loads(path.read_text())
    assert set(ids) == {'train','val','test'}
    assert [len(ids[name]) for name in ('train','val','test')] == [1025,143,134]
    assert len({sample for values in ids.values() for sample in values}) == 1302


def test_fixed_drop_dtw_evaluation_uses_training_space_confidence(evaluation_fixture):
    from dataclasses import replace
    root, checkpoint = evaluation_fixture
    session = EvaluationSession(checkpoint, root, device='cpu', construct_negatives=False)
    session.config = replace(session.config, alignment_loss='soft_drop_dtw',
                             dtw_normalization='aligned_mean', enable_padding_drop=True,
                             preprocessing_mode='p0')
    side = session.view.records[0]['sides'][0]
    line = session.get_line_features(side)
    _, _, geometry = prepare_image(side['image'],
        (session.config.image_height, session.config.image_width),
        session.config.grayscale, session.config.crop, side.get('bbox'), False,
        session.config.binarize, window_width=session.config.window_width,
        window_stride=session.config.window_stride,
        foreground_threshold=session.config.space_foreground_threshold)
    np.testing.assert_allclose(line['space_confidence'],
                               list(reversed(geometry['space_confidence'])))


@pytest.mark.parametrize('mode', ['p0', 'p1', 'p2'])
def test_mode_checkpoint_round_trip(mode, tmp_path):
    from train import build_model, load_checkpoint, save_checkpoint
    from text_embedding import OrthogonalCharEmbedding
    config = resolve_preprocessing_mode(Config(preprocessing_mode=mode, cnn_type='simple',
        cnn_pretrained=False, embedding_dim=128, transformer_layers=1,
        image_height=32, image_width=80, window_width=16, window_stride=8))
    model = build_model(config)
    text = OrthogonalCharEmbedding(128, config.text_vocab_size, config.text_embedding_seed)
    path = tmp_path/'checkpoint.pt'
    save_checkpoint(path, model, None, 1, 1., config, text,
                    {'train':['a'], 'val':['b'], 'test':['c']})
    restored, _, saved_config, _ = load_checkpoint(path, 'cpu')
    assert saved_config.preprocessing_mode == mode
    assert saved_config.original_image_size == (mode == 'p1')
    assert restored.variable_length_windows == (mode != 'p0')
    old = json.loads(json.dumps(__import__('dataclasses').asdict(config)))
    old.pop('preprocessing_mode')
    assert Config(**old).preprocessing_mode == 'legacy'


def test_six_notebook_preprocessing_cells_execute_on_small_image(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from types import SimpleNamespace
    image = np.full((23, 79), 240, dtype=np.uint8)
    image[6:18, 5:70] = 30
    path = tmp_path/'line.png'
    Image.fromarray(image).save(path)
    record = dict(book_id='P3475', sides=[dict(image=str(path), bbox=None)])
    for mode in ('p0','p1','p2'):
        for architecture in ('e7','g1'):
            notebook = ROOT/'notebooks/evaluation'/f'evaluation_preproc_{mode}_{architecture}_depth1.ipynb'
            cells = json.loads(notebook.read_text())['cells']
            preview = next(''.join(cell['source']) for cell in cells
                           if cell.get('id') == f'preprocess-preview-{mode}-{architecture}')
            config = resolve_preprocessing_mode(Config(preprocessing_mode=mode,
                image_height=32, image_width=96, window_width=16, window_stride=8))
            namespace = dict(session=SimpleNamespace(config=config,
                view=SimpleNamespace(records=[record])), Image=Image, prepare_image=prepare_image,
                np=np, plt=plt, display=lambda *_: None)
            exec(compile(preview, str(notebook), 'exec'), namespace)


@pytest.mark.parametrize('mode', ['p0', 'p1', 'p2'])
def test_one_batch_training_smoke_replays_frozen_split(tmp_path, mode):
    from dataloader import create_dataloaders
    from test_dataset import make_named_books
    from train import main
    import torch
    root = make_named_books(tmp_path/'ArabicData2', pages=10)
    # The shared dataset fixture uses uniform images to test indexing. Supply
    # visible strokes here so the positive-coverage guard can train a line.
    for path in root.glob('*/images/*.png'):
        image = np.full((32, 80), 240, dtype=np.uint8)
        image[7:25, 4:76:7] = 20
        Image.fromarray(image).save(path)
    loaders = create_dataloaders(root, dataset_type='real', books=('P3475','P400'),
                                 num_workers=0, balance_books=False)
    manifest = tmp_path/'split.json'
    manifest.write_text(json.dumps({name:[r['sample_id'] for r in loader.dataset.records]
        for name,loader in zip(('train','val','test'),loaders)}))
    result = main(['--dataset',str(root),'--dataset-type','real','--books','P3475,P400',
        '--run-name',f'smoke_{mode}','--output-root',str(tmp_path/'weights'),
        '--split-manifest',str(manifest),'--no-balance-books',
        '--preprocessing-mode',mode,'--image-height','32','--image-width','80',
        '--window-width','16','--window-stride','8', '--cnn-type','simple',
        '--no-cnn-pretrained','--transformer-layers','1','--batch-size','2',
        '--num-workers','0','--epochs','1','--max-batches','1',
        '--alignment-loss','soft_drop_dtw','--dtw-normalization','aligned_mean',
        '--enable-padding-drop','--enable-space-drop',
        '--enable-positive-coverage-constraint','--no-augmentation','--device','cpu'])
    checkpoint = tmp_path/'weights'/f'smoke_{mode}'/'checkpoint_latest.pt'
    saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['config']['preprocessing_mode'] == mode
    assert saved['split_ids']['val'] == json.loads(manifest.read_text())['val']
    assert saved['epoch'] == 1
