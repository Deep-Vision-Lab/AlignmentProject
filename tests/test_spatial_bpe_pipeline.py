import json
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import spatial_bpe.evaluate as evaluation
from spatial_bpe.config import SpatialBPEConfig
from spatial_bpe.data import DEFAULT_SPLITS, load_split_records, select_pairs
from spatial_bpe.encoder import SpatialEncoder
from spatial_bpe.matching import Match, MatchSettings
from spatial_bpe.text import FrozenBPETargets
from spatial_bpe.train import load_checkpoint, main, parse_arguments

ROOT = Path(__file__).resolve().parents[1]
TEXT = 'وتاليفه على اتقانه ورصانه ابوابه وعجائبه وحسن'


@pytest.fixture
def dataset(tmp_path):
    root, ids = tmp_path / 'ArabicData2', {}
    rng = np.random.default_rng(0)
    for book in ('P1', 'P2'):
        for kind in ('images', 'text'):
            (root / book / kind).mkdir(parents=True)
        for n in range(4):
            stem = f'{book}_Im_{n}_line_001'
            pixels = np.full((60, 700), 235, np.uint8)
            pixels[15:45, 30:670] = rng.integers(0, 255, (30, 640))
            Image.fromarray(pixels).save(root / book / 'images' / f'{stem}.png')
            (root / book / 'text' / f'{stem}.txt').write_text('123' if n == 1 and book == 'P2' else TEXT, encoding='utf-8')
            ids[f'ArabicData2:{book}:{stem}'] = 'train' if n < 2 else 'val' if n == 2 else 'test'
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(dict(split_ids={s: [i for i, v in ids.items() if v == s]
                                                for s in ('train', 'val', 'test')})))
    return root, split


def arguments(dataset, output, epochs=1):
    return ['--roots', str(dataset[0]), '--split-file', str(dataset[1]), '--output', str(output), '--device', 'cpu',
            '--set', f'epochs={epochs}', 'batch_size=2', 'num_workers=0']


@pytest.mark.parametrize('preset', ['E0', 'E5', 'E6'])
def test_train_checkpoint_resume_and_reported_lines(dataset, tmp_path, preset):
    out = tmp_path / 'run'
    args = ['--experiment', preset]
    history = main(args + arguments(dataset, out))
    if preset in ('E5', 'E6'):
        for split in ('train', 'val'):
            stats = history[0][split]
            assert min(stats['shift_counts'].values()) > 0
            assert stats['loss'] == pytest.approx(stats['positive_loss'] + .25 * stats['shift_loss'])
    assert np.isfinite(history[0]['train']['loss']) and np.isfinite(history[0]['val']['loss'])
    assert history[0]['train']['unsupervised'] == {'no_content': 1} and history[0]['train']['used'] == 3
    encoder, targets, saved = load_checkpoint(out / 'checkpoint_latest.pt', text=True)
    assert saved['parameters']['text'] == 0
    assert targets.metadata() == FrozenBPETargets.load(ROOT / 'configs/spatial_bpe').metadata()
    assert torch.equal(targets.codebook, FrozenBPETargets.load(ROOT / 'configs/spatial_bpe').codebook)
    with pytest.raises(FileExistsError):
        main(args + arguments(dataset, out))
    resumed = main(args + arguments(dataset, out, epochs=2) + ['--resume'])
    assert [row['epoch'] for row in resumed] == [1, 2]


def test_two_process_ddp_keeps_parameters_identical(dataset, tmp_path):
    script = tmp_path / 'ddp.py'
    script.write_text(
        'import sys, torch, torch.distributed as dist\n'
        'import spatial_bpe.train as t\n'
        'original = dist.destroy_process_group\n'
        'kept = []\n'
        'build = t.SpatialEncoder\n'
        't.SpatialEncoder = lambda c: kept.append(build(c)) or kept[-1]\n'
        'def check():\n'
        '    v = torch.cat([p.detach().flatten() for p in kept[0].parameters()])\n'
        '    rows = [torch.empty_like(v) for _ in range(2)]\n'
        '    dist.all_gather(rows, v)\n'
        '    assert torch.equal(rows[0], rows[1])\n'
        '    print("SYNCED", flush=True)\n'
        '    original()\n'
        't.dist.destroy_process_group = check\n'
        't.main(sys.argv[1:])\n')
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS='1')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    # A fixed local address: hostname rendezvous (--standalone) can hang on macOS.
    process = subprocess.Popen(
        [sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', '--nproc_per_node=2',
         '--master_addr=127.0.0.1', f'--master_port={port}', str(script), *arguments(dataset, tmp_path / 'ddp')],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=ROOT, start_new_session=True)
    try:
        output, errors = process.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        raise
    assert process.returncode == 0, errors[-3000:]
    assert output.count('SYNCED') == 2


def test_missing_split_lines_are_an_error_not_a_silent_drop(dataset):
    root, split = dataset
    content = json.loads(split.read_text())
    content['split_ids']['train'].append('ArabicData2:P1:absent')
    split.write_text(json.dumps(content))
    with pytest.raises(FileNotFoundError, match='absent'):
        load_split_records([root], split)
    assert load_split_records([root], split, allow_partial=True)[1] == ['ArabicData2:P1:absent']


def test_saved_split_is_disjoint():
    ids = json.loads(DEFAULT_SPLITS.read_text())['split_ids']
    pages = {s: {i.rsplit('_line_', 1)[0] for i in v} for s, v in ids.items()}
    assert not (pages['train'] & pages['val'] | pages['train'] & pages['test'] | pages['val'] & pages['test'])


def test_pairs_need_both_lines_in_the_split():
    pairs = [dict(splits=s) for s in (('val', 'val'), ('train', 'val'), ('val', None))]
    assert select_pairs(pairs, 'val') == pairs[:1]


def test_regions_map_right_to_left_to_source_columns(tmp_path):
    encoder = SpatialEncoder(SpatialBPEConfig())
    geometry = dict(source_size=(2048, 100), crop=(0, 0, 2048, 100), scale_x=.5, scale_y=1.28)
    # The first 128 sequence positions are the rightmost quarter of the line.
    assert evaluation.region_columns(encoder, (0, 128), geometry) == (1536, 2048)
    match = Match(1., [dict(a=(0, 128), b=(384, 512))])
    masks = evaluation.predicted_masks(encoder, match, [dict(geometry=geometry)] * 2)
    assert masks[0].nonzero()[0].tolist() == list(range(1536, 2048))
    assert masks[1].nonzero()[0].tolist() == list(range(0, 512))


def test_mask_scores():
    prediction, truth = np.zeros(10, bool), np.zeros(10, bool)
    prediction[2:6], truth[4:8] = True, True
    assert evaluation.mask_scores(prediction, truth) == pytest.approx(dict(iou=2 / 6, precision=.5, recall=.5, f1=.5))


def test_inference_never_touches_text(dataset, monkeypatch):
    """Identical images must align while every text entry point raises."""
    def forbidden(*_, **__):
        raise AssertionError('inference accessed text')
    for name in ('encode', 'forward', 'load', 'from_state'):
        monkeypatch.setattr(FrozenBPETargets, name, forbidden)
    monkeypatch.setattr('spatial_bpe.data.transcript', forbidden)
    encoder = SpatialEncoder(SpatialBPEConfig()).eval()
    image = next((dataset[0] / 'P1/images').glob('*.png'))
    mask = dataset[0] / 'mask.png'
    Image.fromarray(np.full((60, 700), 255, np.uint8)).save(mask)
    pair = dict(id='x', annotation='manual', sides=[dict(image=str(image), mask=str(mask))] * 2)
    summary, _ = evaluation.evaluate_pairs(encoder, [pair], MatchSettings())
    assert summary['iou'] > .9


def test_command_line_overrides():
    _, config = parse_arguments(['--roots', 'x', '--output', 'y', '--experiment', 'E4',
                                 '--set', 'cnn_strides=2,2', 'temperature=.2', 'allow_blanks=false'])
    assert config.cnn_strides == (2, 2) and config.temperature == .2 and config.allow_blanks is False
    assert config.segment_max == 32  # the same 128-pixel limit at stride 4


def test_slurm_launcher_forwards_overrides_and_resumes(tmp_path):
    fake = tmp_path / 'bin'
    fake.mkdir()
    for name, body in (('torchrun', 'printf "%s\\n" "$@"'), ('python', 'exit 0')):
        (fake / name).write_text(f'#!/bin/bash\n{body}\n')
        (fake / name).chmod(0o755)
    env = dict(os.environ, PATH=f'{fake}:{os.environ["PATH"]}', SLURM_SUBMIT_DIR=str(tmp_path), SKIP_CONDA='1',
               SLURM_JOB_NAME='job', EXPERIMENT='E3')
    run = lambda **extra: subprocess.run(['bash', str(ROOT / 'scripts/train/spatial_bpe.sbatch'), 'epochs=3'],
                                         env={**env, **extra}, capture_output=True, text=True, check=True).stdout.split('\n')
    output = run()
    assert output[output.index('--experiment') + 1] == 'E3' and '--resume' not in output
    arguments = output[output.index('--experiment'):]
    _, config = parse_arguments([a for a in arguments if a])
    assert config.epochs == 3 and config.cnn_strides == (1,)
    (tmp_path / 'Weights/job').mkdir(parents=True)
    (tmp_path / 'Weights/job/checkpoint_latest.pt').write_text('x')
    assert '--resume' in run(SLURM_RESTART_COUNT='1')
