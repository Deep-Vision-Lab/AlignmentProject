"""T1/T2 geometry, routing and backward compatibility checks."""
from dataclasses import replace

import pytest
import torch

from parameters import Config, validate_objective
from text_embedding import ARABIC_LETTERS, DCTCharEmbedding, build_text_embedding, dct_character_basis
from train import build_model, load_checkpoint, save_checkpoint
from losses import compute_loss


def experiment_config(subspace='none'):
    return Config(cnn_type='simple', cnn_pretrained=False, image_height=32,
                  transformer_layers=1, transformer_heads=1, attention_mode='local',
                  attention_radius=4, positional_encoding='relative_bias',
                  fusion_mode='none', alignment_embedding='character',
                  character_projection_dim=96, text_embedding_mode='dct',
                  character_subspace_mode=subspace, local_dropout=0.)


def test_dct_codebook_is_fixed_dense_and_orthogonal():
    alphabet, basis = dct_character_basis(96, ARABIC_LETTERS)
    a = DCTCharEmbedding(96, 4096, seed=1)
    b = DCTCharEmbedding(96, 4096, seed=999)
    indices = torch.tensor([a.char_to_index(c) for c in alphabet])
    torch.testing.assert_close(a(indices), b(indices), atol=0, rtol=0)
    torch.testing.assert_close(a(indices), basis.T, atol=0, rtol=0)
    torch.testing.assert_close(basis.T @ basis, torch.eye(len(alphabet)), atol=2e-6, rtol=0)
    assert (basis.abs() > 1e-6).float().mean() > .95
    assert torch.count_nonzero(a(torch.tensor([a.PAD_TOKEN_IDX]))) == 0
    with pytest.raises(ValueError, match='outside fixed DCT inventory'):
        a.encode('ؠ')


def test_t1_unrestricted_t2_projected_and_gradient_flow():
    torch.manual_seed(5)
    t1 = build_model(experiment_config(), initialize=False)
    t2 = build_model(experiment_config('dct'), initialize=False)
    t2.load_state_dict(t1.state_dict(), strict=False)
    image = torch.randn(2, 1, 32, 64)
    a = t1(image)['alignment']
    b = t2(image)['alignment']
    basis = t2.character_subspace_basis
    residual = b - (b @ basis) @ basis.T
    assert residual.abs().max() < 2e-6
    assert (a - (a @ basis) @ basis.T).abs().max() > 1e-3
    b.square().sum().backward()
    assert any(p.grad is not None for p in t2.cnn.parameters())
    assert any(p.grad is not None for p in t2.transformer.parameters())


def test_default_random_mode_remains_backward_compatible():
    old = experiment_config()
    old = replace(old, text_embedding_mode='random', character_subspace_mode='none')
    assert build_text_embedding(old).__class__.__name__ == 'OrthogonalCharEmbedding'
    model = build_model(old, initialize=False)
    assert not hasattr(model, 'character_subspace_basis')
    with pytest.raises(ValueError):
        validate_objective(replace(old, character_subspace_mode='dct'))


@pytest.mark.parametrize('subspace', ['none', 'dct'])
def test_alignment_backward_and_checkpoint_roundtrip(tmp_path, subspace):
    config = experiment_config(subspace)
    model = build_model(config, initialize=False)
    text = build_text_embedding(config)
    output = model(torch.randn(2, 1, 32, 64), space_confidence=torch.zeros(2, 3))
    loss, details = compute_loss(output, ['ابت', 'بجد'], text, config)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.character_projection.weight.grad is not None
    assert torch.isfinite(model.character_projection.weight.grad).all()
    path = tmp_path / 'checkpoint.pt'
    save_checkpoint(path, model, None, 1, float(loss), config, text,
                    dict(train=[], val=[], test=[]))
    restored, restored_text, saved, _ = load_checkpoint(path)
    assert saved.text_embedding_mode == 'dct'
    assert saved.character_subspace_mode == subspace
    torch.testing.assert_close(restored_text.encode('ابت'), text.encode('ابت'))
    torch.testing.assert_close(restored.state_dict()['character_projection.weight'],
                               model.state_dict()['character_projection.weight'])
