"""Focused regression checks for optional residual gates and font GRU."""
from dataclasses import asdict, replace
import hashlib
import json

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.nn import functional as F

from font_adversarial import disentangled_font_loss
from dataset import generate_typed_negative_transcripts
from losses import compute_loss
from parameters import Config, validate_objective
from text_embedding import ARABIC_LETTERS, OrthogonalCharEmbedding
from train import build_model, load_checkpoint
from transformer_encoder import TransformerEncoder


def cfg(**changes):
    base = Config(cnn_type='simple', cnn_pretrained=False, image_height=32,
                  transformer_layers=3, transformer_heads=1, attention_mode='local',
                  attention_radius=2, positional_encoding='relative_bias',
                  fusion_mode='none', alignment_embedding='character',
                  disentangled_font_mode='both', normal_font_weight=.1,
                  adversarial_font_weight=.1, normal_font_level='line',
                  adversarial_font_level='line', adversarial_font_pooling='gru',
                  font_domain_names='A,B', local_dropout=0.)
    return replace(base, **changes)


def test_disabled_gates_equal_standard_residuals():
    torch.manual_seed(3)
    legacy = TransformerEncoder(layers=3, positional_encoding='relative_bias').eval()
    gated = TransformerEncoder(layers=3, positional_encoding='relative_bias',
                               learnable_residual_gates=True, residual_gate_init=1.).eval()
    gated.load_state_dict(legacy.state_dict(), strict=False)
    x = torch.randn(2, 5, 128)
    valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    torch.testing.assert_close(legacy(x, valid), gated(x, valid), atol=0, rtol=0)


@pytest.mark.parametrize('depth', [1, 3, 5])
def test_gates_and_gru_receive_gradients(depth):
    model = build_model(cfg(transformer_layers=depth, learnable_residual_gates=True),
                        initialize=False)
    output = model(torch.randn(2, 1, 32, 64),
                   font_grl_coefficient=.5, space_confidence=torch.zeros(2, 3))
    font_loss, _ = disentangled_font_loss(output, [0, 1], cfg(transformer_layers=depth), .5)
    (output['alignment'].square().sum() + font_loss).backward()
    for bank in (model.transformer.attention_gates, model.transformer.ffn_gates):
        assert len(bank) == depth
        assert all(p.grad is not None and torch.isfinite(p.grad) and p.grad.abs() > 0 for p in bank)
    assert model.adversarial_font_gru.weight_ih_l0.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.cnn.parameters())


def test_gru_ignores_padding_and_blank_windows():
    torch.manual_seed(7)
    model = build_model(cfg(transformer_layers=1), initialize=False).eval()
    images = torch.randn(2, 1, 32, 64)
    valid = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    confidence = torch.tensor([[0., .95, 0.], [0., 0., .95]])
    with torch.no_grad():
        a = model(images, token_valid=valid, space_confidence=confidence,
                  font_grl_coefficient=.5, font_ink_pixels=[[8, 0, 0], [8, 8, 0]])
        b_images = images.clone()
        b_images[0, :, :, 48:] = 999.
        b = model(b_images, token_valid=valid, space_confidence=confidence,
                  font_grl_coefficient=.5, font_ink_pixels=[[8, 0, 0], [8, 8, 0]])
    torch.testing.assert_close(a['disentangled_font_logits']['adversarial'],
                               b['disentangled_font_logits']['adversarial'])
    assert a['font_eligible'].sum(dim=1).tolist() == [1, 2]


def test_gru_reverses_encoder_gradient_once_only():
    torch.manual_seed(9)
    model = build_model(cfg(transformer_layers=1), initialize=False)
    features = torch.randn(2, 3, 96, requires_grad=True)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    from font_adversarial import reverse_gradient
    from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
    rows = [features[i, mask[i]] for i in range(2)]
    padded = pad_sequence(rows, batch_first=True)
    lengths = [len(row) for row in rows]
    def classify(sequence):
        packed = pack_padded_sequence(sequence, lengths, batch_first=True, enforce_sorted=False)
        return model.adversarial_font_classifier(model.adversarial_font_gru(packed)[1][-1])
    loss = F.cross_entropy(classify(reverse_gradient(padded, .4)), torch.tensor([0, 1]))
    loss.backward()
    reversed_gradient = features.grad.clone()
    head_grad = model.adversarial_font_gru.weight_ih_l0.grad.clone()
    model.zero_grad(set_to_none=True)
    features.grad = None
    reference_rows = [features[i, mask[i]] for i in range(2)]
    F.cross_entropy(classify(pad_sequence(reference_rows, batch_first=True)),
                    torch.tensor([0, 1])).backward()
    torch.testing.assert_close(reversed_gradient, -.4 * features.grad)
    torch.testing.assert_close(head_grad, model.adversarial_font_gru.weight_ih_l0.grad)
    assert reversed_gradient[~mask].abs().sum() == 0


def test_checkpoint_round_trip_and_architecture_mismatch(tmp_path):
    config = cfg(transformer_layers=1, learnable_residual_gates=True)
    validate_objective(config)
    model = build_model(config, initialize=False)
    text = OrthogonalCharEmbedding(96, config.text_vocab_size, config.text_embedding_seed)
    split = {'train': [], 'val': [], 'test': []}
    payload = dict(format_version=1, architecture_family='simple-alignment-core',
                   config=asdict(config), model=model.state_dict(), text_embedding=text.state_dict(),
                   initialization='test', split_ids=split,
                   split_manifest_sha256=hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest())
    path = tmp_path / 'checkpoint.pt'
    torch.save(payload, path)
    loaded, _, resolved, _ = load_checkpoint(path)
    assert resolved.adversarial_font_pooling == 'gru' and loaded.transformer.attention_gates is not None
    payload['config']['learnable_residual_gates'] = False
    torch.save(payload, path)
    with pytest.raises(RuntimeError):
        load_checkpoint(path)


def test_bf16_forward_backward():
    config = cfg(transformer_layers=1, learnable_residual_gates=True)
    model = build_model(config, initialize=False)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        output = model(torch.randn(2, 1, 32, 64),
                       space_confidence=torch.zeros(2, 3), font_grl_coefficient=.5)
    font, _ = disentangled_font_loss(output, [0, 1], config, .5)
    (font + output['alignment'].square().mean()).backward()
    assert torch.isfinite(font)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def _ddp_worker(rank, rendezvous, result, empty_second=False):
    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank, world_size=2)
    try:
        config = cfg(transformer_layers=1, learnable_residual_gates=True)
        torch.manual_seed(19)
        model = build_model(config, initialize=False).eval()
        ddp = DistributedDataParallel(model, find_unused_parameters=True)
        images = torch.randn(2, 1, 32, 64, generator=torch.Generator().manual_seed(31))
        confidence = torch.ones(1, 3) if empty_second and rank == 1 else torch.zeros(1, 3)
        output = ddp(images[rank:rank+1], space_confidence=confidence,
                     font_grl_coefficient=.4)
        loss, _ = disentangled_font_loss(output, [rank], config, .5, distributed=True)
        loss.backward()
        if rank == 0:
            torch.save({name: p.grad.detach().clone() for name, p in model.named_parameters()
                        if p.grad is not None}, result)
    finally:
        dist.destroy_process_group()


def test_two_rank_gru_gradient_matches_single_population(tmp_path):
    config = cfg(transformer_layers=1, learnable_residual_gates=True)
    torch.manual_seed(19)
    model = build_model(config, initialize=False).eval()
    images = torch.randn(2, 1, 32, 64, generator=torch.Generator().manual_seed(31))
    output = model(images, space_confidence=torch.zeros(2, 3), font_grl_coefficient=.4)
    loss, _ = disentangled_font_loss(output, [0, 1], config, .5)
    loss.backward()
    reference = {name: p.grad.detach().clone() for name, p in model.named_parameters()
                 if p.grad is not None}
    path = str(tmp_path / 'grads.pt')
    mp.spawn(_ddp_worker, args=(str(tmp_path / 'rendezvous'), path), nprocs=2)
    distributed = torch.load(path, weights_only=True)
    for name, expected in reference.items():
        torch.testing.assert_close(distributed[name], expected, atol=3e-5, rtol=3e-4)


def test_two_rank_gru_with_empty_eligible_rank(tmp_path):
    config = cfg(transformer_layers=1, learnable_residual_gates=True)
    torch.manual_seed(19)
    model = build_model(config, initialize=False).eval()
    images = torch.randn(2, 1, 32, 64, generator=torch.Generator().manual_seed(31))
    confidence = torch.tensor([[0., 0., 0.], [1., 1., 1.]])
    output = model(images, space_confidence=confidence, font_grl_coefficient=.4)
    loss, stats = disentangled_font_loss(output, [0, 1], config, .5)
    assert stats['included'].tolist() == [3, 0]
    loss.backward()
    reference = {name: p.grad.detach().clone() for name, p in model.named_parameters()
                 if p.grad is not None}
    path = str(tmp_path / 'empty_grads.pt')
    mp.spawn(_ddp_worker, args=(str(tmp_path / 'empty_rendezvous'), path, True), nprocs=2)
    distributed = torch.load(path, weights_only=True)
    for name, expected in reference.items():
        torch.testing.assert_close(distributed[name], expected, atol=3e-5, rtol=3e-4)


@pytest.mark.parametrize('cnn_type', ['simple', 'resnet18'])
def test_short_typed_training_smoke(cnn_type):
    config = cfg(cnn_type=cnn_type, transformer_layers=1, learnable_residual_gates=True,
                 alignment_loss='soft_drop_dtw', dtw_normalization='aligned_mean',
                 enable_padding_drop=True, negative_loss_type='hybrid_typed',
                 negative_count=4, negative_curriculum_epochs=0,
                 negative_target_mode='uniform_ratio', alphabet_inventory=ARABIC_LETTERS,
                 font_grl_schedule='dann')
    validate_objective(config)
    model = build_model(config, initialize=False).train()
    text = OrthogonalCharEmbedding(96, config.text_vocab_size, config.text_embedding_seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    transcripts = ['ابتثجحخ', 'بتثجحخد']
    generated = [generate_typed_negative_transcripts(t, sample_id=f'line-{i}', seed=42)
                 for i, t in enumerate(transcripts)]
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        output = model(torch.randn(2, 1, 32, 64),
                       space_confidence=torch.zeros(2, 3), font_grl_coefficient=.3)
        # The classifier sees the original visual inputs once; textual
        # candidates are consumed only by the alignment objective below.
        assert output['disentangled_font_logits']['adversarial'].shape == (2, 2)
        font_before, _ = disentangled_font_loss(output, [0, 1], config, .3)
        alignment, detail = compute_loss(output, transcripts, text, config,
            negative_texts=[row[0] for row in generated],
            negative_metadata=[row[2] for row in generated])
        font, _ = disentangled_font_loss(output, [0, 1], config, .3)
        torch.testing.assert_close(font_before, font)
        objective = alignment + font
        assert torch.isfinite(objective) and detail['strong_count'] == 4
        objective.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
