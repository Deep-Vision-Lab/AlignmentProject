from pathlib import Path

import pytest
import torch

from spatial_bpe.alignment import SHIFTS, segmental_loss, shifted_negatives, shifted_text_contrastive
from spatial_bpe.config import experiment
from spatial_bpe.encoder import SpatialEncoder
from spatial_bpe.text import FrozenBPETargets
from spatial_bpe.train import TrainingModel, load_checkpoint, run_epoch, save_checkpoint


@pytest.mark.parametrize('rtl', [True, False])
def test_e5_one_vector_per_window_and_fine_positions(rtl):
    model = SpatialEncoder(experiment('E5', rtl=rtl)).eval()
    images = torch.randn(1, 1, 128, 1024)
    with torch.no_grad():
        out, stages = model(images, return_stages=True)
        torch.testing.assert_close(out, model(images))
        assert stages['cnn'].shape == (1, 63, 8, 64, 16)
        assert len([m for m in model.cnn.modules() if isinstance(m, torch.nn.Conv2d)]) == 2
        assert stages['cnn_window_vectors'].shape == stages['window_context'].shape == (1, 63, 512)
        assert stages['transformer_input'] is stages['cnn_window_vectors']
        assert stages['transformer_layers'][0].shape == out.shape == (1, 512, 512)
        ref = model.cnn(images)
        torch.testing.assert_close(ref, stages['spatial'], rtol=1e-4, atol=1e-6)
        for w in (0, 17, 62):
            start = (62 - w if rtl else w) * 8
            expected = ref[..., start:start+16].mean(-1).flatten(1)
            torch.testing.assert_close(stages['cnn_window_vectors'][:, w], expected)


def test_shifts_match_explicit_fixed_assignment_and_gradients():
    torch.manual_seed(4)
    costs = torch.rand(3, 7, 3, 5, requires_grad=True)
    ids = torch.tensor([[1,2,3,4,5], [2,2,3,-1,-1], [3,-1,-1,-1,-1]])
    sizes = (ids >= 0).sum(1)
    blank = torch.ones(3, 7, dtype=torch.bool)
    kw = dict(minimum=1, temperature=.15)
    base = segmental_loss(costs, blank, sizes, **kw)
    loss, post = segmental_loss(costs, blank, sizes, return_posterior=True, **kw)
    torch.testing.assert_close(base, loss)
    assert not post.requires_grad
    torch.testing.assert_close(post.sum((1,2)), (ids >= 0).float())
    grad = lambda x: torch.autograd.grad(x.sum(), costs, retain_graph=True)[0]
    torch.testing.assert_close(grad(loss), grad(base))
    penalties, counts = shifted_negatives(costs, post, ids, sizes, .1)
    assert SHIFTS == (-2,-1,1,2)
    assert counts.tolist() == [[3,4,4,3], [1,1,1,1], [0,0,0,0]]
    reference = []
    for b, length in enumerate(sizes.tolist()):
        terms = []
        for i in range(length):
            for j in range(length):
                if abs(i-j) in (1,2) and ids[b,i] != ids[b,j]:
                    diff = post[b,:,:,i] - post[b,:,:,j]
                    terms.append((.1 + (diff * costs[b,:,:,i]).sum()).relu())
        reference.append(torch.stack(terms).mean() if terms else costs.new_zeros(()))
    reference = torch.stack(reference)
    torch.testing.assert_close(penalties, reference)
    torch.testing.assert_close(grad(penalties), grad(reference))
    assert (grad(penalties)[1,:,:,3:] == 0).all()


@pytest.mark.parametrize('seq', [[1], [1,1], [1,1,1]])
def test_no_valid_negative(seq):
    m = len(seq)
    c = torch.ones(1, m, 1, m, requires_grad=True)
    loss, n = shifted_negatives(c, torch.eye(m).view_as(c), torch.tensor([seq]), torch.tensor([m]), .1)
    assert n.sum() == loss.item() == 0
    loss.backward()
    assert c.grad.abs().sum() == 0


def test_two_sided_neighbors_no_wrap():
    # A perfect assignment incurs no penalty. Deliberately corrupt only
    # the second neighbor, then the far end, which must never be compared.
    eye = torch.eye(5)[None,:,None,:]
    costs = 1 - eye
    ids = torch.arange(5)[None]
    get = lambda: shifted_negatives(costs, eye, ids, torch.tensor([5]), .1)[0].item()
    assert get() == 0
    costs[0,4,0,0] = 0
    assert get() == 0
    costs[0,2,0,0] = 0
    assert get() == pytest.approx(.1 / 14)


@pytest.mark.parametrize('preset', ['E5', 'E6'])
def test_shift_training_bf16_and_image_only_reload(tmp_path, preset):
    config = experiment(preset, image_width=96, segment_max=24)
    targets = FrozenBPETargets.load(Path(__file__).resolve().parents[1] / 'configs/spatial_bpe')
    model = TrainingModel(SpatialEncoder(config), targets)
    texts = ['ا ب ت ث ج', 'ا ا ا ا', '123']
    batch = dict(image=torch.randn(3,1,128,96), text=texts, id=['a','b','c'],
                 blank=torch.zeros(3,48,dtype=torch.bool))
    opt = torch.optim.AdamW(model.parameters(), lr=.0001)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        value, _ = model(batch['image'], batch['blank'], texts)
    assert value.dtype == torch.float32 and value.isfinite()
    value.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    report = run_epoch(model, [batch], torch.device('cpu'), config, opt)
    assert report['used'] == 2 and report['shift_counts'] == {-2:3,-1:4,1:4,2:3}
    assert report['loss'] == pytest.approx(report['positive_loss'] + .25 * report['shift_loss'])
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    path = tmp_path / f'{preset}.pt'
    save_checkpoint(path, model.encoder, targets, opt, 1, 1., [], 'split')
    encoder, text, _ = load_checkpoint(path)
    assert text is None and encoder.config == config
    torch.testing.assert_close(encoder(batch['image']), model.encoder.eval()(batch['image']))


def test_e6_matches_literal_text_shifts_with_unequal_visual_spans():
    torch.manual_seed(6)
    ids = torch.tensor([[3, 6, 2, 5, 4], [3, 3, 2, -1, -1], [3, -1, -1, -1, -1]])
    lengths = (ids >= 0).sum(1)
    costs = torch.rand(3, 8, 3, 5, requires_grad=True)
    _, p = segmental_loss(costs, torch.ones(3, 8, dtype=torch.bool), lengths,
                          minimum=1, temperature=.1, return_posterior=True)
    actual, counts = shifted_text_contrastive(costs, p, ids, lengths, .2)
    assert counts.tolist() == [[3,4,4,3],[1,1,1,1],[0,0,0,0]]
    reference = []
    for b, n in enumerate(lengths.tolist()):
        terms = []
        for i in range(n):
            rivals = [j for j in range(n) if 1 <= abs(i-j) <= 2 and ids[b,i] != ids[b,j]]
            if rivals:
                # Same image span distribution for every candidate token.
                logits = torch.stack([-(p[b,:,:,i] * costs[b,:,:,j]).sum()/.2 for j in [i]+rivals])
                terms.append(-logits.log_softmax(0)[0])
        reference.append(torch.stack(terms).mean() if terms else costs.new_zeros(()))
    expected = torch.stack(reference)
    torch.testing.assert_close(actual, expected)
    grad = lambda x: torch.autograd.grad(x.sum(), costs, retain_graph=True)[0]
    torch.testing.assert_close(grad(actual), grad(expected), atol=1e-6, rtol=1e-5)
    assert grad(actual)[1,:,:,3:].abs().sum() == 0


def test_e6_prefers_correct_text_and_excludes_end_wrap():
    ids = torch.arange(5)[None]
    p = torch.eye(5)[None,:,None,:]
    costs = (1 - p).requires_grad_()
    loss, _ = shifted_text_contrastive(costs, p, ids, torch.tensor([5]), .1)
    loss.backward()
    assert costs.grad[0,0,0,0] > 0 and costs.grad[0,0,0,2] < 0
    assert costs.grad[0,0,0,4] == 0
    confused, _ = shifted_text_contrastive(p, p, ids, torch.tensor([5]), .1)
    assert confused > loss


@pytest.mark.parametrize('length',[1,2,4])
def test_e6_no_candidates(length):
    c = torch.rand(1, length, 1, length, requires_grad=True)
    p = torch.eye(length).view_as(c)
    loss, counts = shifted_text_contrastive(c, p, torch.ones(1,length,dtype=torch.long),
                                           torch.tensor([length]), .1)
    assert counts.sum() == loss.item() == 0
    loss.backward()
    assert c.grad.abs().sum() == 0
