"""Context-only alignment and masked relative attention regression checks."""
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from losses import compute_loss
from parameters import Config, validate_objective
from text_embedding import ARABIC_LETTERS, OrthogonalCharEmbedding
from train import build_model, load_checkpoint, save_checkpoint
from transformer_encoder import TransformerEncoder
from dataset import generate_typed_negative_transcripts


def context_config(**changes):
    return replace(Config(cnn_type='simple', cnn_pretrained=False,
                          image_height=32, image_width=64, local_dropout=0.,
                          transformer_layers=1, transformer_heads=1,
                          attention_mode='local', attention_radius=2,
                          positional_encoding='relative_bias', fusion_mode='none',
                          alignment_embedding='context', position_prior=0.,
                          dtw_normalization='aligned_mean'), **changes)


def test_local_attention_mask_and_relative_bias():
    transformer = TransformerEncoder(layers=1, heads=1, attention_mode='local',
                                     attention_radius=2, positional_encoding='relative_bias')
    valid = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    mask = transformer._attention_mask(valid, 6, 0, torch.float32, valid.device)[0]
    assert mask[0, 2] == 0 and mask[0, 3] < -1000 and mask[2, 4] < -1000
    tokens = torch.randn(1, 6, 128)
    transformer.eval()
    with torch.no_grad():
        _, baseline = transformer(tokens, valid, return_diagnostics=True)
    with torch.no_grad():
        transformer.relative_bias[0][0, 129] = 6.0
    mask = transformer._attention_mask(valid, 6, 0, torch.float32, valid.device)[0]
    assert mask[0, 1] == 6.0 and mask[1, 0] == 0.0
    _, diagnostics = transformer(tokens, valid, return_diagnostics=True)
    weights = diagnostics[0]['attention'][0, 0]
    assert weights[0, 1] > baseline[0]['attention'][0, 0, 0, 1]
    assert torch.isfinite(weights).all()
    assert weights[0, 3] < 1e-6 and weights[2, 4] < 1e-6
    assert weights[0, 1] > 0


@pytest.mark.parametrize('depth', [1, 3, 5])
@pytest.mark.parametrize('radius', [2, 4, 8])
def test_requested_depths_and_radii(depth, radius):
    encoder = TransformerEncoder(layers=depth, heads=1, attention_mode='local',
                                 attention_radius=radius, positional_encoding='relative_bias')
    y = encoder(torch.randn(1, 5, 128), torch.ones(1, 5, dtype=torch.bool))
    assert y.shape == (1, 5, 128) and torch.isfinite(y).all()
    traced, attentions, layers = encoder(torch.randn(1, 5, 128),
        torch.ones(1, 5, dtype=torch.bool), return_diagnostics=True,
        return_layer_features=True)
    assert traced.shape == y.shape and len(attentions) == len(layers) == depth


def test_padding_and_attention_diagnostics_preserve_outputs():
    model = build_model(context_config()).eval()
    a = torch.randn(1, 1, 32, 64)
    padded = torch.cat([a, torch.randn(1, 1, 32, 32)], dim=-1)
    with torch.no_grad():
        reference = model(a)
        masked = model(padded, token_valid=torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool))
        traced = model(a, return_attention=True, return_layer_features=True)
        masked_traced = model(padded, token_valid=torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool),
                              return_layer_features=True)
    torch.testing.assert_close(reference['alignment'][reference['token_valid']],
                               masked['alignment'][masked['token_valid']], atol=1e-5, rtol=1e-5)
    assert masked['physical_window_indices'][0][masked['token_valid'][0]].tolist() == [2, 1, 0]
    torch.testing.assert_close(reference['alignment'], traced['alignment'], atol=1e-6, rtol=1e-6)
    for name in ('cnn', 'layer_1'):
        torch.testing.assert_close(
            traced['layer_features'][name][traced['token_valid']],
            masked_traced['layer_features'][name][masked_traced['token_valid']],
            atol=1e-5, rtol=1e-5)
    assert reference['layer_features'] is None
    assert set(traced['layer_features']) == {'cnn', 'layer_1'}
    torch.testing.assert_close(traced['layer_features']['cnn'], traced['local'])
    assert traced['layer_features']['layer_1'].shape == traced['local'].shape
    assert not traced['layer_features']['layer_1'].requires_grad
    assert traced['attention_diagnostics'][0]['attention'].shape == (1, 1, 3, 3)
    assert reference['fused'] is None and reference['fusion_gate'] is None


def test_context_loss_reaches_cnn_transformer_and_ignores_fused():
    cfg = context_config()
    model = build_model(cfg)
    text = OrthogonalCharEmbedding(cfg.embedding_dim, cfg.text_vocab_size, cfg.text_embedding_seed)
    output = model(torch.randn(2, 1, 32, 64))
    assert output['local'].shape == output['context'].shape == output['alignment'].shape == (2, 3, 128)
    torch.testing.assert_close(output['alignment'].norm(dim=-1), torch.ones(2, 3), atol=1e-5, rtol=1e-5)
    total, stats = compute_loss(output, ['باب', 'سلام'], text, cfg)
    assert torch.isfinite(total) and stats['evaluated'] == 2
    total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.cnn.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.transformer.parameters())
    assert model.transformer.relative_bias[0].grad is not None
    assert model.transformer.relative_bias[0].grad.abs().sum() > 0
    assert model.fusion is None


def test_config_and_checkpoint_roundtrip(tmp_path):
    cfg = context_config()
    validate_objective(cfg)
    with pytest.raises(ValueError, match='alignment'):
        validate_objective(replace(cfg, alignment_embedding='fused'))
    model = build_model(cfg)
    text = OrthogonalCharEmbedding(cfg.embedding_dim, cfg.text_vocab_size, cfg.text_embedding_seed)
    path = tmp_path / 'context.pt'
    save_checkpoint(path, model, None, 1, 1., cfg, text, dict(train=[], val=[], test=[]))
    restored, _, saved_config, _ = load_checkpoint(path)
    assert saved_config.alignment_embedding == 'context'
    assert restored.fusion is None
    assert set(restored.state_dict()) == set(model.state_dict())


def test_dual_font_heads_and_grl():
    from font_adversarial import font_adversarial_loss
    cfg = context_config(font_adversarial=True, font_feature_source='both',
                         font_domain_names='A,B', font_loss_weight=.1,
                         font_local_head_weight=.5, font_context_head_weight=1.)
    model = build_model(cfg)
    output = model(torch.randn(2, 1, 32, 64), font_grl_coefficient=.5,
                   space_confidence=torch.zeros(2, 3))
    assert set(output['font_logits']) == {'local', 'context'}
    font_loss, stats = font_adversarial_loss(output, [0, 1], cfg, .5)
    assert torch.isfinite(font_loss) and stats['count'] == 6
    assert (stats['correct'] <= stats['included']).all()
    font_loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.transformer.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.cnn.parameters())


def test_context_bf16_forward_backward():
    cfg = context_config()
    model = build_model(cfg)
    text = OrthogonalCharEmbedding(cfg.embedding_dim, cfg.text_vocab_size, cfg.text_embedding_seed)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        output = model(torch.randn(1, 1, 32, 64))
    loss, _ = compute_loss(output, ['باب'], text, cfg)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_resnet18_context_alignment_gradients():
    cfg = context_config(cnn_type='resnet18', cnn_pretrained=False)
    model = build_model(cfg)
    text = OrthogonalCharEmbedding(cfg.embedding_dim, cfg.text_vocab_size, cfg.text_embedding_seed)
    output = model(torch.randn(1, 1, 32, 64))
    loss, _ = compute_loss(output, ['باب'], text, cfg)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.cnn.backbone.conv1.weight.grad is not None
    assert model.cnn.backbone.conv1.weight.grad.abs().sum() > 0
    assert model.transformer.layers[0].self_attn.in_proj_weight.grad is not None


def test_typed_negatives_use_context_and_ignore_invalid_windows():
    cfg = context_config(negative_loss_type='hybrid_typed', negative_count=4,
                         negative_dtw_weight=0., negative_target_mode='uniform_ratio',
                         negative_curriculum_epochs=0, space_mode='off')
    model = build_model(cfg).eval()
    text = OrthogonalCharEmbedding(cfg.embedding_dim, cfg.text_vocab_size, cfg.text_embedding_seed)
    source = 'ابتثجحخ'
    text.letter_evidence_prior = {'vocabulary': list(ARABIC_LETTERS)}
    generated = [generate_typed_negative_transcripts(source, sample_id=f'line-{i}', epoch=1)
                 for i in range(2)]
    output = model(torch.randn(2, 1, 32, 96),
                   token_valid=torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool))
    args = dict(negative_texts=[row[0] for row in generated],
                negative_metadata=[row[2] for row in generated])
    loss, stats = compute_loss(output, [source, source], text, cfg, **args)
    assert torch.isfinite(loss)
    assert stats['strong_count'] == 4 and stats['local_count'] == 2 and stats['order_count'] == 2
    altered = dict(output, context=output['context'].clone())
    altered['context'][~output['token_valid']] = 1000.
    same, _ = compute_loss(altered, [source, source], text, cfg, **args)
    torch.testing.assert_close(loss, same)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in model.transformer.parameters())


def _context_ddp_worker(rank, rendezvous):
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        from font_adversarial import font_adversarial_loss
        cfg = context_config(font_adversarial=True, font_feature_source='both', font_domain_names='A,B')
        model = DistributedDataParallel(build_model(cfg))
        text = OrthogonalCharEmbedding(cfg.embedding_dim, cfg.text_vocab_size, cfg.text_embedding_seed)
        output = model(torch.randn(1, 1, 32, 64), space_confidence=torch.zeros(1, 3),
                       font_grl_coefficient=.5)
        loss, _ = compute_loss(output, ['باب'], text, cfg, distributed_statistics=True)
        font_loss, font_stats = font_adversarial_loss(output, [rank], cfg, .5, distributed=True)
        loss = loss + font_loss
        loss.backward()
        assert torch.isfinite(loss)
        assert font_stats['count'] == 3
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.module.cnn.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.module.transformer.parameters())
        assert all(any(p.grad is not None for p in head.parameters())
                   for head in model.module.font_classifiers.values())
    finally:
        dist.destroy_process_group()


def test_context_only_two_rank_ddp(tmp_path):
    mp.spawn(_context_ddp_worker, args=(str(tmp_path / 'rendezvous'),), nprocs=2)
