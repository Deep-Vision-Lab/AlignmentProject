from dataclasses import replace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image, ImageDraw

from dataloader import BalancedDomainSampler
from font_adversarial import reverse_gradient, grl_coefficient, font_adversarial_loss
from parameters import Config
from train import add_font_heads_for_finetune, build_model, load_checkpoint, main, save_checkpoint, _validation_mask_scores
from text_embedding import OrthogonalCharEmbedding
from test_dataset import make_book_lines


def config(source='local'):
    return Config(cnn_type='simple', cnn_pretrained=False, image_height=32,
                  image_width=64, font_adversarial=True, font_domain_names='A,B',
                  font_feature_source=source, font_classifier_hidden_dim=8,
                  num_workers=0, batch_size=2)


def test_grl_reverses_once_and_schedules_increase():
    x = torch.tensor([1.], requires_grad=True)
    w = torch.tensor([2.], requires_grad=True)
    (reverse_gradient(x, .4) * w).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([-.8]))
    torch.testing.assert_close(w.grad, torch.tensor([1.]))
    c = replace(config(), font_grl_schedule='dann')
    assert grl_coefficient(c, 0) == 0
    assert 0 < grl_coefficient(c, .5) < grl_coefficient(c, 1) <= c.font_grl_lambda


def test_sources_shapes_blank_and_pad_invariance_and_bf16():
    for source in ('local', 'context', 'fused', 'local_fused'):
        c = config(source)
        model = build_model(c)
        images = torch.randn(2, 1, 32, 64)
        valid = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
        confidence = torch.tensor([[0., 1., 0.], [0., 0., 1.]])
        with torch.autocast('cpu', dtype=torch.bfloat16):
            output = model(images, token_valid=valid, space_confidence=confidence,
                           font_grl_coefficient=.5)
        assert set(output['font_logits']) == ({'local', 'fused'} if source == 'local_fused' else {source})
        assert all(logits.shape == (2, 3, 2) for logits in output['font_logits'].values())
        loss, stats = font_adversarial_loss(output, [0, 1], c, .5)
        assert stats['count'] == 3 and torch.isfinite(loss)
        output2 = dict(output, font_logits={key: value.clone() for key, value in output['font_logits'].items()})
        for value in output2['font_logits'].values():
            value[~(output['token_valid'] & (output['space_confidence'] < .95))] = 1000
        changed, _ = font_adversarial_loss(output2, [0, 1], c, .5)
        torch.testing.assert_close(loss, changed)
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.cnn.parameters())
        assert any(p.grad is not None for p in model.font_classifiers.parameters())


def test_balanced_sampler_and_checkpoint_roundtrip(tmp_path):
    class Dataset:
        records = ([dict(book_id='A', sides=[dict(group_id='a')])] * 2 +
                   [dict(book_id='B', sides=[dict(group_id='b')])] * 5)
    s0 = BalancedDomainSampler(Dataset(), seed=9, rank=0, world_size=2)
    s1 = BalancedDomainSampler(Dataset(), seed=9, rank=1, world_size=2)
    indices = list(s0) + list(s1)
    assert len(indices) == 10 and sum(i < 2 for i in indices) == 5
    assert list(s0) == list(s0)
    c = config()
    model = build_model(c)
    text = OrthogonalCharEmbedding(c.embedding_dim, c.text_vocab_size, c.text_embedding_seed)
    path = tmp_path / 'model.pt'
    save_checkpoint(path, model, None, 1, 1., c, text, dict(train=[], val=[], test=[]))
    restored, _, loaded, _ = load_checkpoint(path)
    assert loaded.font_adversarial and set(restored.font_classifiers) == {'local'}
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items())
    probe = torch.randn(1, 1, 32, 64)
    model.eval()
    with torch.no_grad():
        expected = model(probe)
        for parameter in model.font_classifiers.parameters():
            parameter.add_(100.)
        actual = model(probe)
    assert not expected['font_logits'] and not actual['font_logits']
    for key in ('local', 'context', 'fused'):
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)


def test_one_batch_training_smoke(tmp_path):
    root = make_book_lines(tmp_path / 'data', pages=10)
    for path in root.glob('Book*/images/*.png'):
        image = Image.open(path).convert('L')
        ImageDraw.Draw(image).rectangle((10, 8, 50, 25), fill=20)
        image.save(path)
    result = main(['--dataset', str(root), '--dataset-type', 'real', '--books', 'A,B',
                   '--run-name', 'font_smoke', '--output-root', str(tmp_path / 'weights'),
                   '--font-adversarial', '--font-loss-weight', '0.1',
                   '--cnn-type', 'simple', '--no-cnn-pretrained', '--num-workers', '0',
                   '--image-height', '32', '--image-width', '64', '--batch-size', '2',
                   '--epochs', '1', '--max-batches', '1', '--augmentation',
                   '--split-mode', 'group'])
    _, _, loaded, saved = load_checkpoint(result / 'checkpoint_latest.pt')
    assert loaded.font_domain_names == 'A:writer-A,B:writer-B'
    assert saved['metrics']['train']['font_windows'] > 0
    assert saved['metrics']['train']['font_loss'] > 0
    assert saved['metrics']['validation']['positive_dtw'] is not None


def _ddp_worker(rank, rendezvous):
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        c = config('local_fused')
        torch.manual_seed(1)
        wrapped = torch.nn.parallel.DistributedDataParallel(build_model(c))
        image = torch.randn(2, 1, 32, 64)
        confidence = torch.zeros(2, 3)
        if rank == 1:
            confidence[0, 1:] = 1.
        output = wrapped(image, space_confidence=confidence, font_grl_coefficient=.5)
        loss, stats = font_adversarial_loss(output, [0, 1], c, .5, distributed=True)
        loss.backward()
        assert stats['count'] in (4, 6)
        assert wrapped.module.cnn.projection[0].weight.grad is not None
        assert all(p.grad is not None for p in wrapped.module.font_classifiers.parameters())
    finally:
        dist.destroy_process_group()


def test_two_rank_ddp_gradients(tmp_path):
    mp.spawn(_ddp_worker, args=(str(tmp_path / 'rendezvous'),), nprocs=2)


def test_validation_masks_use_existing_source_coordinate_matcher(tmp_path):
    mask = Image.new('L', (64, 32), 0)
    ImageDraw.Draw(mask).rectangle((8, 0, 28, 31), fill=255)
    path = tmp_path / 'gt.png'; mask.save(path)
    geometry = dict(source_size=[64, 32], crop=[0, 0, 64, 32],
                    scale_x=1., real_width=64, model_size=[64, 32])
    batch = dict(sample_id=['pair'], geometry=[[geometry, geometry]])
    vectors = torch.randn(2, 3, 128)
    output = dict(fused=vectors, token_valid=torch.ones(2, 3, dtype=torch.bool),
                  physical_window_indices=torch.tensor([[2, 1, 0], [2, 1, 0]]))
    records = {'pair': dict(sides=[dict(mask=str(path)), dict(mask=str(path))])}
    scores = _validation_mask_scores(batch, output, records, config())
    assert len(scores) == 1 and len(scores[0]) == 4
    assert all(0 <= value <= 1 for value in scores[0])


def test_domain_loss_equal_weight_for_different_widths():
    c = replace(config(), font_loss_weight=1.)
    logits = torch.tensor([[[2., 0.], [9., 0.], [9., 0.]],
                           [[2., 0.], [2., 0.], [2., 0.]]], requires_grad=True)
    output = dict(font_logits={'local': logits},
                  token_valid=torch.tensor([[True, False, False], [True, True, True]]),
                  space_confidence=torch.zeros(2, 3))
    loss, stats = font_adversarial_loss(output, [0, 1], c, .5)
    expected = torch.nn.functional.cross_entropy(torch.tensor([[2., 0.], [2., 0.]]),
                                                 torch.tensor([0, 1]))
    torch.testing.assert_close(loss, expected)
    assert stats['count'] == 4 and stats['domain_line_counts'].tolist() == [1., 1.]
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, 1:]) == 0


def test_sampler_keeps_multi_domain_pairs_and_interleaves_lines():
    class Pairs:
        records = [dict(sides=[dict(domain_id='A'), dict(domain_id='B')])] * 4
    assert sorted(BalancedDomainSampler(Pairs())) == list(range(4))
    class Lines:
        records = ([dict(sides=[dict(domain_id='A')])] * 2 +
                   [dict(sides=[dict(domain_id='B')])] * 5)
    indices = list(BalancedDomainSampler(Lines()))
    assert all((a < 2) != (b < 2) for a, b in zip(indices[::2], indices[1::2]))


def test_add_font_heads_preserves_baseline_features():
    c = config()
    baseline = build_model(replace(c, font_adversarial=False, font_domain_names=''))
    model = add_font_heads_for_finetune(baseline, c, 'cpu')
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    assert set(model.font_classifiers) == {'local'}
    x = torch.randn(1, 1, 32, 64)
    baseline.eval(); model.eval()
    with torch.no_grad():
        torch.testing.assert_close(baseline(x)['fused'], model(x)['fused'], rtol=0, atol=0)
