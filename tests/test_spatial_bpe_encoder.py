import pytest
import torch
from torch.nn import functional as F

from spatial_bpe.config import SpatialBPEConfig, experiment
from spatial_bpe.encoder import SpatialEncoder, parameter_counts
from spatial_bpe.segments import pooled_features, segment_embeddings, segment_validity


@pytest.mark.parametrize('name', ['E0', 'E1', 'E2', 'E3', 'E4'])
def test_forward_shapes_and_fixed_final_dimension(name):
    config = experiment(name)
    model = SpatialEncoder(config).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 1, 128, 1024))
    assert out.shape == (1, model.geometry.length, model.geometry.feature_dim)
    assert model.projection.out_features == 128 and model.projection.in_features == model.geometry.feature_dim


def test_stages_are_exposed_without_compression():
    model = SpatialEncoder(SpatialBPEConfig(transformer_layers=2)).eval()
    with torch.no_grad():
        contextual, stages = model(torch.randn(1, 1, 128, 1024), return_stages=True)
    assert stages['cnn'].shape == (1, 63, 8, 64, 16) and stages['spatial'].shape == (1, 8, 64, 512)
    assert stages['transformer_input'].shape == contextual.shape == (1, 512, 512)
    assert len(stages['transformer_layers']) == 2 and stages['contextual_spatial'].shape == (1, 8, 64, 512)


def test_reading_order_is_right_to_left():
    """Changing the rightmost pixels must affect the first sequence positions only."""
    model = SpatialEncoder(SpatialBPEConfig(attention_radius=16)).eval()
    image = torch.zeros(1, 1, 128, 1024)
    changed = image.clone()
    changed[..., 1000:] = 1.
    with torch.no_grad():
        moved = (model(changed) - model(image)).abs().amax((0, 2)) > 1e-6
    # pixels >= 1000 touch physical positions >= 500 (sequence 0..11/12), plus the attention radius
    assert moved[:12].all() and not moved[13 + 16:].any()
    assert model.physical_positions()[0] == 511 and model.physical_positions()[-1] == 0


def test_attention_is_local_and_trainable_bias_is_relative():
    model = SpatialEncoder(SpatialBPEConfig(attention_radius=8)).eval()
    assert model.transformer.relative_bias[0].shape == (1, 17)
    _, diagnostics = model.transformer(torch.randn(1, 512, 512), return_diagnostics=True)
    weights = diagnostics[0]['attention'][0, 0]
    distance = (torch.arange(512)[:, None] - torch.arange(512)[None]).abs()
    assert weights[distance > 8].max() == 0 and weights[distance <= 8].min() > 0


def test_wrong_input_size_is_rejected():
    with pytest.raises(ValueError, match='Expected'):
        SpatialEncoder(SpatialBPEConfig())(torch.zeros(1, 1, 128, 1000))


def test_segment_layout_matches_explicit_pool_then_project():
    torch.manual_seed(0)
    hidden, projection = torch.randn(2, 12, 6, requires_grad=True), torch.nn.Linear(6, 5)
    embeddings, valid = segment_embeddings(hidden, projection, 2, 5)
    assert embeddings.shape == (2, 12, 4, 5) and torch.equal(valid, segment_validity(12, 2, 5))
    literal = torch.zeros_like(embeddings)
    for t in range(12):
        for n, d in enumerate(range(2, 6)):
            if t - d + 1 >= 0:
                literal[:, t, n] = F.normalize(projection(hidden[:, t - d + 1:t + 1].mean(1)), dim=-1)
    torch.testing.assert_close(embeddings, literal, atol=1e-5, rtol=1e-5)
    probe = torch.randn_like(embeddings)
    fast = torch.autograd.grad((embeddings * probe).sum(), (hidden, projection.weight), retain_graph=True)
    slow = torch.autograd.grad((literal * probe).sum(), (hidden, projection.weight))
    for a, b in zip(fast, slow):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(embeddings[:, valid].norm(dim=-1), torch.ones(2, int(valid.sum())))
    pooled = pooled_features(hidden, 2, 5)
    torch.testing.assert_close(pooled[:, 7, 1], hidden[:, 5:8].mean(1))


def test_default_candidate_count():
    assert int(segment_validity(512, 1, 64).sum()) == 512 * 64 - 64 * 63 // 2 == 30752


def test_parameter_counts():
    counts = parameter_counts(SpatialEncoder(SpatialBPEConfig()))
    assert counts['cnn'] == 8 * 9 + 8 and counts['projection'] == 512 * 128 + 128 and counts['text'] == 0
    assert counts['total'] == sum(counts[k] for k in ('cnn', 'transformer', 'projection'))


def test_batch_matches_single_lines():
    model, images = SpatialEncoder(SpatialBPEConfig()).eval(), torch.randn(3, 1, 128, 1024)
    with torch.no_grad():
        torch.testing.assert_close(model(images), torch.cat([model(x[None]) for x in images]),
                                   atol=1e-5, rtol=1e-4)
