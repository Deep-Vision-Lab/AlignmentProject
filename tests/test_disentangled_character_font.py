"""Character/font projection and required-letter alignment checks."""
from dataclasses import replace
from collections import Counter

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from dtw import soft_drop_dtw
from font_adversarial import disentangled_font_loss
from losses import compute_loss
from parameters import Config, validate_objective
from text_embedding import ARABIC_LETTERS, OrthogonalCharEmbedding
from train import build_model, load_checkpoint, save_checkpoint
from dataset import generate_typed_negative_transcripts


def config(**changes):
    return replace(Config(cnn_type='simple', cnn_pretrained=False, image_height=32,
                          image_width=64, transformer_layers=1, transformer_heads=1,
                          attention_mode='local', attention_radius=2,
                          positional_encoding='relative_bias', fusion_mode='none',
                          alignment_embedding='character', character_projection_dim=96,
                          font_projection_dim=32, disentangled_font_mode='both',
                          normal_font_weight=.1, adversarial_font_weight=.1,
                          font_domain_names='A,B', local_dropout=0.,
                          position_prior=0., dtw_normalization='aligned_mean'), **changes)


@pytest.mark.parametrize('mode', ['both', 'normal', 'adversarial', 'disabled'])
@pytest.mark.parametrize('dimension', [96, 128])
def test_head_modes_dimensions_and_alignment_independence(mode, dimension):
    changes = dict(disentangled_font_mode=mode, character_projection_dim=dimension,
                   normal_font_weight=.1 if mode in {'normal', 'both'} else 0.,
                   adversarial_font_weight=.1 if mode in {'adversarial', 'both'} else 0.)
    cfg = config(**changes)
    validate_objective(cfg)
    model = build_model(cfg).eval()
    images = torch.randn(2, 1, 32, 64)
    with torch.no_grad():
        before = model(images, font_grl_coefficient=.5)
        for parameter in model.font_projection.parameters():
            parameter.add_(10.)
        for module in (model.normal_font_classifier, model.adversarial_font_classifier):
            if module is not None:
                for parameter in module.parameters():
                    parameter.add_(10.)
        after = model(images, font_grl_coefficient=.5)
    assert before['character'].shape == (2, 3, dimension)
    assert before['font'].shape == (2, 3, 32)
    assert before['fused'] is None and before['fusion_gate'] is None
    torch.testing.assert_close(before['alignment'], after['alignment'], atol=0, rtol=0)
    assert set(before['disentangled_font_logits']) == (
        {'normal', 'adversarial'} if mode == 'both' else set() if mode == 'disabled' else {mode})


def test_alignment_gradients_and_classifier_gradient_directions():
    cfg = config()
    model = build_model(cfg)
    text = OrthogonalCharEmbedding(96, cfg.text_vocab_size, cfg.text_embedding_seed)
    output = model(torch.randn(2, 1, 32, 64), font_grl_coefficient=.4,
                   space_confidence=torch.zeros(2, 3))
    alignment, info = compute_loss(output, ['ابت', 'بجد'], text, cfg)
    assert info['evaluated'] == 2 and torch.isfinite(alignment)
    alignment.backward(retain_graph=True)
    assert model.character_projection.weight.grad.abs().sum() > 0
    assert model.font_projection.weight.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.cnn.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.transformer.parameters())

    # Use independent tensors to isolate each classifier's sign at its input.
    normal = output['font'].detach().requires_grad_()
    character = output['character'].detach().requires_grad_()
    normal_logits = model.normal_font_classifier(normal.mean(1))
    from font_adversarial import reverse_gradient
    adversarial_logits = model.adversarial_font_classifier(reverse_gradient(character, .4))
    from torch.nn import functional as F
    labels = torch.tensor([0, 1])
    n_loss = F.cross_entropy(normal_logits, labels)
    a_loss = F.cross_entropy(adversarial_logits.mean(1), labels)
    n_loss.backward(retain_graph=True)
    normal_gradient = normal.grad.clone()
    a_loss.backward()
    assert normal_gradient.abs().sum() > 0 and character.grad.abs().sum() > 0
    # The classifier parameters receive ordinary CE gradients; the input has GRL's negative coefficient.
    reference = character.detach().requires_grad_()
    F.cross_entropy(model.adversarial_font_classifier(reference).mean(1), labels).backward()
    torch.testing.assert_close(character.grad, -.4 * reference.grad)


def test_blank_padding_and_mixed_line_aggregation():
    cfg = config()
    model = build_model(cfg).eval()
    images = torch.randn(2, 1, 32, 64)
    valid = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    confidence = torch.tensor([[0., .95, 0.], [0., 0., .95]])
    with torch.no_grad():
        output = model(images, token_valid=valid, space_confidence=confidence,
                       font_grl_coefficient=.4, font_ink_pixels=[[8, 0, 0], [0, 0, 0]])
    assert output['font_eligible'].sum().item() == 3
    loss, stats = disentangled_font_loss(output, [0, 1], cfg, .5)
    assert torch.isfinite(loss)
    assert stats['included'].tolist() == [1, 2]
    assert stats['excluded_blank'].tolist() == [1, 1]
    assert stats['excluded_pad'].tolist() == [1, 0]
    altered = images.clone()
    altered[0, :, :, 48:] = 1000  # padding-only window must not affect any valid representation
    with torch.no_grad():
        other = model(altered, token_valid=valid, space_confidence=confidence,
                      font_grl_coefficient=.4, font_ink_pixels=[[8, 0, 0], [0, 0, 0]])
    torch.testing.assert_close(output['character'][valid], other['character'][valid])


def test_character_and_font_heads_bf16_forward_backward():
    cfg = config()
    model = build_model(cfg)
    text = OrthogonalCharEmbedding(96, cfg.text_vocab_size, cfg.text_embedding_seed)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        output = model(torch.randn(2, 1, 32, 64),
                       space_confidence=torch.zeros(2, 3), font_grl_coefficient=.5)
    alignment, _ = compute_loss(output, ['ابت', 'بجد'], text, cfg)
    font, _ = disentangled_font_loss(output, [0, 1], cfg, .5)
    (alignment + font).backward()
    assert torch.isfinite(alignment + font)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_required_order_and_padding_in_drop_dtw():
    correct = torch.full((4, 4), 6.)
    correct[torch.arange(4), torch.arange(4)] = .1
    wrong = correct[:, torch.tensor([2, 3, 0, 1])]
    background = torch.zeros(4)
    kw = dict(gamma=.05, position_prior=0., text_drop_cost=4., space_drop_cost=.1)
    good = soft_drop_dtw(correct, background, **kw)
    bad = soft_drop_dtw(wrong, background, **kw)
    assert good < bad
    padded = torch.cat([correct, torch.full((2, 4), -999.)])
    padded.requires_grad_()
    energy = soft_drop_dtw(padded, torch.tensor([0., 0., 0., 0., 1., 1.]),
                           valid_windows=torch.tensor([1, 1, 1, 1, 0, 0]), **kw)
    torch.testing.assert_close(energy, good)
    energy.backward()
    assert padded.grad[:4].abs().sum() > 0
    assert padded.grad[4:].abs().sum() == 0
    # Optional transcript space is skippable, required letter columns are not.
    spaced = torch.cat([correct[:, :2], torch.full((4, 1), 6.), correct[:, 2:]], 1)
    with_space = soft_drop_dtw(spaced, background, space_columns=torch.tensor([0, 0, 1, 0, 0]),
                               space_skip_penalty=.1, **kw)
    assert torch.isfinite(with_space) and with_space < bad


def test_typed_negatives_use_character_head_only():
    cfg = config(negative_loss_type='hybrid_typed', negative_count=4,
                 negative_target_mode='uniform_ratio', negative_curriculum_epochs=0,
                 alphabet_inventory=ARABIC_LETTERS)
    model = build_model(cfg).eval()
    text = OrthogonalCharEmbedding(96, cfg.text_vocab_size, cfg.text_embedding_seed)
    source = 'ابتثجحخ'
    negatives, counts, metadata = generate_typed_negative_transcripts(source, sample_id='line-1')
    assert counts['requested'] == counts['generated'] == 4
    assert Counter(item['negative_type'] for item in metadata) == {
        'strong_global': 2, 'local_substitution': 1, 'order_negative': 1}
    assert Counter(negatives[-1]) == Counter(source) and negatives[-1] != source
    images = torch.randn(1, 1, 32, 64)
    with torch.no_grad():
        before = model(images, font_grl_coefficient=.5)
        for parameter in model.font_projection.parameters():
            parameter.add_(7.)
        after = model(images, font_grl_coefficient=.5)
    first, first_stats = compute_loss(before, [source], text, cfg,
                                      negative_texts=[negatives], negative_metadata=[metadata])
    second, second_stats = compute_loss(after, [source], text, cfg,
                                        negative_texts=[negatives], negative_metadata=[metadata])
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert first_stats['strong_count'] == second_stats['strong_count'] == 2
    assert first_stats['order_count'] == second_stats['order_count'] == 1


def test_checkpoint_roundtrip_and_old_context_checkpoint(tmp_path):
    cfg = config()
    model = build_model(cfg)
    text = OrthogonalCharEmbedding(96, cfg.text_vocab_size, cfg.text_embedding_seed)
    path = tmp_path / 'disentangled.pt'
    save_checkpoint(path, model, None, 1, 1., cfg, text, dict(train=[], val=[], test=[]))
    restored, restored_text, saved, _ = load_checkpoint(path)
    assert saved.alignment_embedding == 'character'
    assert restored_text.embedding.embedding_dim == 96
    assert set(restored.state_dict()) == set(model.state_dict())


def _font_ddp_worker(rank, rendezvous, result_path):
    dist.init_process_group('gloo', init_method='file://' + rendezvous,
                            rank=rank, world_size=2)
    try:
        cfg = config()
        torch.manual_seed(19)
        model = build_model(cfg).eval()
        ddp = DistributedDataParallel(model, find_unused_parameters=True)
        generator = torch.Generator().manual_seed(31)
        images = torch.randn(2, 1, 32, 64, generator=generator)
        output = ddp(images[rank:rank+1], space_confidence=torch.zeros(1, 3),
                     font_grl_coefficient=.4)
        loss, _ = disentangled_font_loss(output, [rank], cfg, .5, distributed=True)
        loss.backward()
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()
                 if p.grad is not None}
        if rank == 0:
            torch.save(grads, result_path)
    finally:
        dist.destroy_process_group()


def test_disentangled_font_ddp_matches_single_population(tmp_path):
    cfg = config()
    torch.manual_seed(19)
    model = build_model(cfg).eval()
    images = torch.randn(2, 1, 32, 64, generator=torch.Generator().manual_seed(31))
    output = model(images, space_confidence=torch.zeros(2, 3), font_grl_coefficient=.4)
    loss, _ = disentangled_font_loss(output, [0, 1], cfg, .5)
    loss.backward()
    reference = {name: p.grad.detach().clone() for name, p in model.named_parameters()
                 if p.grad is not None}
    path = str(tmp_path / 'ddp_grads.pt')
    mp.spawn(_font_ddp_worker, args=(str(tmp_path / 'rendezvous'), path), nprocs=2)
    distributed = torch.load(path, weights_only=True)
    for name in reference:
        torch.testing.assert_close(distributed[name], reference[name], atol=2e-5, rtol=2e-4)
