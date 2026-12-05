"""Contracts for the local read-only diagnostics."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
import torch

from scripts.eval import font_dann_local_analysis as audit
from parameters import Config
from train import build_model


def test_control_masks_are_exact_shared_source_intersection(tmp_path):
    image = tmp_path / 'source.png'
    pixels = np.tile(np.arange(100, dtype=np.uint8), (32, 1))
    Image.fromarray(pixels).save(image)
    ctx = SimpleNamespace(out=tmp_path)
    pair = audit.controlled_pair(ctx, image, 'sample', 'font', 'same_font_control')
    masks = [np.asarray(Image.open(p)) > 0 for p in pair['masks']]
    assert masks[0].shape == masks[1].shape == (32, 80)
    assert masks[0][:, 20:].all() and not masks[0][:, :20].any()
    assert masks[1][:, :60].all() and not masks[1][:, 60:].any()
    assert pair['label_source'].startswith('known shared source-pixel')


def test_image_encoding_needs_no_transcript_and_keeps_model_state(tmp_path):
    path = tmp_path / 'pixels_only.png'
    pixels = np.full((32, 96), 255, np.uint8)
    pixels[8:24, 10:80] = 20
    Image.fromarray(pixels).save(path)
    cfg = Config(cnn_type='simple', cnn_pretrained=False, image_height=32,
                 image_width=96, num_workers=0)
    model = build_model(cfg, initialize=False).eval().requires_grad_(False)
    ctx = SimpleNamespace(cfg=cfg, device=torch.device('cpu'), threshold=.8, min_ink=8)
    before = audit.digest_state(model)
    result = audit.encode_image(ctx, model, path)
    assert audit.digest_state(model) == before
    assert set(result['features']) == {'local', 'context', 'fused'}
    assert all(len(v) == len(result['include']) for v in result['features'].values())
    assert not model.training


def test_missing_inputs_are_rejected_without_opening(tmp_path):
    with pytest.raises(FileNotFoundError, match='without downloading'):
        audit.require_local(tmp_path / 'missing.pt')


def test_inference_adapter_restores_saved_alphabet_prior(tmp_path):
    from text_embedding import OrthogonalCharEmbedding
    cfg = Config(cnn_type='simple', cnn_pretrained=False, image_height=32,
                 image_width=96, num_workers=0)
    model = build_model(cfg, initialize=False)
    text = OrthogonalCharEmbedding(cfg.embedding_dim, cfg.text_vocab_size, cfg.text_embedding_seed)
    prior = {'vocabulary': ['ا', 'ب'], 'prior': [.5, .5]}
    torch.save({'model': model.state_dict(), 'text_embedding': text.state_dict(),
                'letter_evidence_prior': prior}, tmp_path / 'checkpoint_best.pt')
    ctx = SimpleNamespace(cfg=cfg, folder=tmp_path, device=torch.device('cpu'))
    restored, reference, hashes = audit.load_inference(ctx, 'best')
    assert reference.letter_evidence_prior == prior
    assert not restored.training and not reference.training
    assert audit.digest_state(model) == hashes[0]


def test_optional_offloaded_latest_is_not_opened(tmp_path, monkeypatch):
    history = [{'epoch': 20, 'train': {'total_loss': 2.8},
                'validation': {'total_loss': 2.9}}]
    torch.save({'epoch': 19, 'config': {}, 'split_ids': {}}, tmp_path / 'checkpoint_best.pt')
    # Even an existing placeholder must never be handed to torch.load.
    (tmp_path / 'checkpoint_latest.pt').write_bytes(b'cloud placeholder')
    original = audit.local_file
    monkeypatch.setattr(audit, 'local_file', lambda p:
                        False if Path(p).name == 'checkpoint_latest.pt' else original(p))
    checkpoints, names = audit.checkpoint_metadata(tmp_path, history)
    assert names == ('best',)
    assert checkpoints['best']['available_for_inference']
    assert checkpoints['latest']['epoch'] == 20
    assert checkpoints['latest']['metrics'] is history[-1]
    assert not checkpoints['latest']['available_for_inference']
    assert 'history.json only' in checkpoints['latest']['analysis_metadata_source']


def test_both_materialized_checkpoints_are_used(tmp_path):
    for name, epoch in [('best', 19), ('latest', 20)]:
        torch.save({'epoch': epoch, 'config': {}, 'split_ids': {}},
                   tmp_path / f'checkpoint_{name}.pt')
    checkpoints, names = audit.checkpoint_metadata(tmp_path, [{'epoch': 20}])
    assert names == ('best', 'latest')
    assert checkpoints['latest']['analysis_metadata_source'] == 'checkpoint_latest.pt'
    assert checkpoints['latest']['available_for_inference']


def test_missing_best_checkpoint_still_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match='without downloading'):
        audit.checkpoint_metadata(tmp_path, [{'epoch': 20}])
