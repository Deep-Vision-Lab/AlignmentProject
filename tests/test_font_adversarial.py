from dataclasses import replace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image, ImageDraw

from dataloader import BalancedDomainSampler
from font_adversarial import reverse_gradient, grl_coefficient, font_adversarial_loss
from losses import compute_loss
from parameters import Config
from train import build_model, load_checkpoint, main, save_checkpoint, _validation_mask_scores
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


def test_mixed_global_batches_and_blank_dot_preservation():
    class Dataset:
        records = ([dict(book_id='A', sides=[{}])] * 3 +
                   [dict(book_id='B', sides=[{}])] * 7)
    samplers = [BalancedDomainSampler(Dataset(), seed=3, rank=rank, world_size=2,
                                      batch_size=2) for rank in range(2)]
    rows = [list(s) for s in samplers]
    assert rows == [list(s) for s in samplers]
    for start in range(0, len(rows[0]), 2):
        domains = [int(index >= 3) for rank in range(2)
                   for index in rows[rank][start:start+2]]
        assert set(domains) == {0, 1}
    c = config()
    logits = torch.tensor([[[0., 2.], [0., 2.], [0., 2.], [0., 2.]]],
                          requires_grad=True)
    output = dict(token_valid=torch.tensor([[1, 1, 1, 0]], dtype=torch.bool),
                  space_confidence=torch.tensor([[.0, .95, .95, .0]]),
                  physical_window_indices=torch.tensor([[3, 2, 1, -1]]),
                  font_logits={'local': logits})
    loss, stats = font_adversarial_loss(output, [0], c, .5,
                                         ink_pixels=[[0, 0, 8, 0]])
    assert torch.isfinite(loss)
    assert stats['included'].tolist() == [2, 0]
    assert stats['excluded_blank'].tolist() == [1, 0]
    assert stats['excluded_pad'].tolist() == [1, 0]
    loss.backward()
    assert logits.grad[0, 0].abs().sum() > 0
    assert logits.grad[0, 1].abs().sum() > 0
    assert logits.grad[0, 2].abs().sum() == 0
    assert logits.grad[0, 3].abs().sum() == 0


def test_local_positive_auxiliary_both_dtw_modes():
    for mode in ('soft_dtw', 'soft_drop_dtw'):
        c = replace(config(), font_adversarial=False, alignment_loss=mode,
                    dtw_normalization='aligned_mean', enable_padding_drop=mode == 'soft_drop_dtw',
                    enable_space_drop=mode == 'soft_drop_dtw',
                    local_positive_dtw_weight=.3)
        model = build_model(c)
        text = OrthogonalCharEmbedding(c.embedding_dim, c.text_vocab_size, c.text_embedding_seed)
        image = torch.randn(2, 1, 32, 64)
        out = model(image, space_confidence=torch.zeros(2, 3))
        loss, stats = compute_loss(out, ['ابت', 'بجل'], text, c)
        assert torch.isfinite(loss) and stats['local_positive_evaluated'] == 2
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.cnn.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.transformer.parameters())
        off = replace(c, local_positive_dtw_weight=0.)
        old, old_stats = compute_loss(out, ['ابت', 'بجل'], text, off)
        torch.testing.assert_close(loss.detach(), old.detach() + .3 *
                                   torch.tensor(stats['local_positive_dtw']))


def test_local_auxiliary_does_not_directly_update_transformer():
    c = replace(config(), font_adversarial=False, positive_dtw_weight=0.,
                local_positive_dtw_weight=1., dtw_normalization='aligned_mean')
    model = build_model(c)
    text = OrthogonalCharEmbedding(c.embedding_dim, c.text_vocab_size, c.text_embedding_seed)
    out = model(torch.randn(2, 1, 32, 64), space_confidence=torch.zeros(2, 3))
    loss, _ = compute_loss(out, ['ابت', 'بجل'], text, c)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.cnn.parameters())
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in model.transformer.parameters())
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in model.fusion.parameters())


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


def test_baseline_checkpoint_can_initialize_adversarial_run(tmp_path):
    root = make_book_lines(tmp_path / 'books', pages=10)
    shared = ['--dataset', str(root), '--dataset-type', 'real', '--books', 'A,B',
              '--output-root', str(tmp_path / 'weights'), '--cnn-type', 'simple',
              '--no-cnn-pretrained', '--num-workers', '0', '--image-height', '32',
              '--image-width', '64', '--batch-size', '2', '--epochs', '1',
              '--max-batches', '1']
    baseline = main(shared + ['--run-name', 'baseline'])
    source, _, _, _ = load_checkpoint(baseline / 'checkpoint_latest.pt')
    tuned = main(shared + ['--run-name', 'tuned', '--finetune',
                           str(baseline / 'checkpoint_latest.pt'), '--font-adversarial',
                           '--balance-font-domains', '--local-positive-dtw-weight', '0.0'])
    _, _, config, saved = load_checkpoint(tuned / 'checkpoint_latest.pt')
    assert config.font_adversarial and config.local_positive_dtw_weight == 0
    assert saved['optimizer'] is not None
    assert any(key.startswith('font_classifiers.') for key in saved['model'])
    assert all(key in saved['model'] for key in source.state_dict())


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


def _macro_ddp_worker(rank, rendezvous):
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        c = config()
        features = torch.tensor([[[1., .1], [.2, 1.], [0., 0.]],
                                 [[.3, .7], [1., .4], [0., 0.]],
                                 [[.9, .2], [.4, 1.], [.2, .1]],
                                 [[.1, 1.], [.2, .8], [0., 0.]]])
        valid = torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 0]], dtype=torch.bool)
        labels = [0, 0, 1, 1]
        weight = torch.nn.Parameter(torch.tensor([[.4, -.3], [-.1, .6]]))
        sl = slice(rank * 2, rank * 2 + 2)
        out = dict(token_valid=valid[sl], space_confidence=torch.zeros(2, 3),
                   font_logits={'local': features[sl] @ weight})
        loss, _ = font_adversarial_loss(out, labels[sl], c, .5, distributed=True)
        loss.backward()
        gradient = weight.grad.clone()
        dist.all_reduce(gradient)
        gradient /= 2
        if rank == 0:
            reference = torch.nn.Parameter(weight.detach().clone())
            full = dict(token_valid=valid, space_confidence=torch.zeros(4, 3),
                        font_logits={'local': features @ reference})
            expected, _ = font_adversarial_loss(full, labels, c, .5)
            expected.backward()
            torch.testing.assert_close(gradient, reference.grad, rtol=1e-6, atol=1e-7)
    finally:
        dist.destroy_process_group()


def test_macro_font_loss_ddp_matches_single_device(tmp_path):
    mp.spawn(_macro_ddp_worker, args=(str(tmp_path / 'macro_rendezvous'),), nprocs=2)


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
