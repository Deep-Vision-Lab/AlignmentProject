import itertools
import math

import pytest
import torch

from spatial_bpe.alignment import (alignment_loss, best_path, log_path_count, segmental_loss)
from spatial_bpe.config import SpatialBPEConfig
from spatial_bpe.encoder import SpatialEncoder
from spatial_bpe.text import FrozenBPETargets, train_bpe

LINES = ['وتاليفه على اتقانه ورصانه ابوابه وعجائبه وحسن', 'وقضاء حاجتك وانه ليعرض الي ان الامر'] * 4


def enumerate_paths(costs, blank, tokens, minimum, blank_cost):
    """Every (cost, segments) path by explicit recursion."""
    t_max, count = costs.shape[:2]

    def walk(t, k):
        if t == t_max:
            if k == tokens:
                yield 0., ()
            return
        if blank[t]:
            for cost, path in walk(t + 1, k):
                yield cost + blank_cost, path
        if k < tokens:
            for n in range(count):
                stop = t + minimum + n
                if stop <= t_max:
                    for cost, path in walk(stop, k + 1):
                        yield cost + float(costs[stop - 1, n, k]), ((t, stop, k),) + path
    return list(walk(0, 0))


CASES = list(itertools.product([5, 8], [1, 3], [(1, 3), (2, 4)], [0., .3]))


@pytest.mark.parametrize('t,tokens,bounds,blank_cost', CASES)
@pytest.mark.parametrize('gamma', [.05, 1.])
def test_loss_count_gradient_and_viterbi_match_brute_force(t, tokens, bounds, blank_cost, gamma):
    generator = torch.Generator().manual_seed(t * 10 + tokens)
    low, high = bounds
    costs = torch.rand(1, t, high - low + 1, tokens, dtype=torch.float64, generator=generator).requires_grad_()
    blank = torch.rand(1, t, generator=generator) < .5
    paths = enumerate_paths(costs[0], blank[0], tokens, low, blank_cost)
    lengths = torch.tensor([tokens])
    count = log_path_count(blank, lengths, low, high)
    if not paths:
        assert count.item() == -math.inf
        with pytest.raises(ValueError, match='without a valid'):
            segmental_loss(costs, blank, lengths, minimum=low, temperature=gamma)
        return
    assert round(math.exp(count.item())) == len(paths)
    totals = torch.tensor([p[0] for p in paths], dtype=torch.float64)
    expected = -gamma * (torch.logsumexp(-totals / gamma, 0) - math.log(len(paths))) / tokens
    loss = segmental_loss(costs, blank, lengths, minimum=low, temperature=gamma, blank_cost=blank_cost)
    torch.testing.assert_close(loss[0], expected)
    assert totals.min() / tokens - 1e-9 <= loss.item() <= totals.mean() / tokens + 1e-9
    gradient, = torch.autograd.grad(loss.sum(), costs)
    weight = torch.softmax(-totals / gamma, 0)
    posterior = torch.zeros_like(gradient[0])
    for w, (_, path) in zip(weight, paths):
        for start, stop, k in path:
            posterior[stop - 1, stop - start - low, k] += w
    torch.testing.assert_close(gradient[0], posterior / tokens)
    value, path = best_path(costs[0], blank[0], low, blank_cost)
    assert value == pytest.approx(totals.min().item())
    assert (tuple(path) in {p[1] for p in paths if abs(p[0] - value) < 1e-9})


def test_numerical_gradient():
    costs = torch.rand(2, 6, 3, 3, dtype=torch.float64, requires_grad=True)
    blank, lengths = torch.tensor([[1, 0, 0, 1, 0, 1], [0, 1, 0, 0, 0, 0]]).bool(), torch.tensor([3, 2])
    assert torch.autograd.gradcheck(lambda c: segmental_loss(
        c, blank, lengths, minimum=1, temperature=.3, blank_cost=.1), costs)


def test_batching_equals_single_lines_and_ignores_padding():
    costs = torch.rand(3, 9, 4, 4, dtype=torch.float64)
    blank, lengths = torch.rand(3, 9) < .4, torch.tensor([4, 3, 4])
    options = dict(minimum=1, temperature=.2)
    batch = segmental_loss(costs, blank, lengths, **options)
    costs[1, :, :, 3] = 1e6  # padding column of the short line
    torch.testing.assert_close(segmental_loss(costs, blank, lengths, **options), batch)
    for i, n in enumerate(lengths.tolist()):
        single = segmental_loss(costs[i:i + 1, ..., :n], blank[i:i + 1], lengths[i:i + 1], **options)
        torch.testing.assert_close(single[0], batch[i])


def test_path_normalization_changes_values_but_not_gradients():
    costs = torch.rand(1, 10, 4, 3, dtype=torch.float64, requires_grad=True)
    blank, lengths = torch.zeros(1, 10).bool(), torch.tensor([3])
    results = [segmental_loss(costs, blank, lengths, minimum=1, temperature=.1, normalization=mode)
               for mode in ('log_mean_exp', 'log_sum_exp')]
    count = log_path_count(blank, lengths, 1, 4)
    torch.testing.assert_close(results[0] - results[1], .1 * count / 3)
    a, b = (torch.autograd.grad(r.sum(), costs)[0] for r in results)
    torch.testing.assert_close(a, b)
    # With identical costs, more available paths cannot lower the normalized loss.
    flat = torch.full((1, 10, 4, 3), .7, dtype=torch.float64)
    for mask in (blank, torch.ones(1, 10).bool()):
        torch.testing.assert_close(segmental_loss(flat, mask, lengths, minimum=1, temperature=.1),
                                   torch.tensor([.7], dtype=torch.float64))


def test_written_positions_cannot_be_blanked():
    costs = torch.ones(1, 6, 2, 1, dtype=torch.float64)
    lengths = torch.tensor([1])
    blank = torch.tensor([[1, 1, 0, 0, 1, 1]]).bool()
    assert best_path(costs[0], blank[0], 1)[1] == [(2, 4, 0)]
    blank[0, 4] = False  # three written positions no longer fit one token of length <= 2
    assert log_path_count(blank, lengths, 1, 2).item() == -math.inf


@pytest.fixture(scope='module')
def targets():
    return FrozenBPETargets(train_bpe(LINES, vocab_size=60))


def test_end_to_end_gradients_and_problem_reporting(targets):
    config = SpatialBPEConfig()
    model = SpatialEncoder(config)
    texts = [LINES[0], 'كتاب پ', '123', 'ا', LINES[1]]
    blank = torch.zeros(5, 512, dtype=torch.bool)
    loss, report = alignment_loss(model(torch.randn(5, 1, 128, 1024)), model.projection, texts,
                                  targets, blank, config)
    assert {i: p[0] for i, p in report['problems'].items()} == {
        1: 'contains_unk', 2: 'no_content', 3: 'infeasible_path'}
    assert report['problems'][1][1] == ['پ'] and report['used_indices'] == [0, 4]
    assert loss.item() == pytest.approx(sum(report['line_losses']) / 2, rel=1e-5)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_batch_without_usable_lines_still_reaches_every_projection_parameter(targets):
    model = SpatialEncoder(SpatialBPEConfig())
    loss, report = alignment_loss(model(torch.randn(1, 1, 128, 1024)), model.projection, ['123'],
                                  targets, torch.zeros(1, 512).bool(), model.config)
    loss.backward()
    assert loss.item() == 0 and report['used'] == 0
    assert all(p.grad is not None for p in model.parameters())


def test_bf16_autocast_is_finite_and_close_to_full_precision(targets):
    torch.manual_seed(0)
    model, images = SpatialEncoder(SpatialBPEConfig()), torch.randn(2, 1, 128, 1024)
    args = (model.projection, LINES[:2], targets, torch.zeros(2, 512).bool(), model.config)
    full, _ = alignment_loss(model(images), *args)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        mixed, _ = alignment_loss(model(images), *args)
    mixed.backward()
    assert mixed.dtype == torch.float32 and mixed.item() == pytest.approx(full.item(), abs=.01)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize('device', ['cuda', 'mps'])
def test_accelerator_matches_cpu(device, targets):
    if not (torch.cuda.is_available() if device == 'cuda' else torch.backends.mps.is_available()):
        pytest.skip(f'{device} is unavailable')
    torch.manual_seed(0)
    model, images = SpatialEncoder(SpatialBPEConfig()), torch.randn(2, 1, 128, 1024)
    blank, results = torch.rand(2, 512) < .2, []
    for where in ('cpu', device):
        model.to(where).zero_grad()
        targets.to(where)
        loss, report = alignment_loss(model(images.to(where)), model.projection, LINES[:2], targets,
                                      blank.to(where), model.config)
        loss.backward()
        results.append((loss.item(), report['used'], model.projection.weight.grad.cpu().clone()))
    targets.to('cpu')
    assert results[0][1] == results[1][1] == 2
    assert results[0][0] == pytest.approx(results[1][0], abs=1e-4)
    torch.testing.assert_close(results[0][2], results[1][2], atol=1e-4, rtol=1e-2)
