import numpy as np
import pytest
import torch

from spatial_bpe.alignment import segmental_loss
from spatial_bpe.config import SpatialBPEConfig
from spatial_bpe.diagnostics import (box_positions, collapse_loss, identity_separation, localization, token_accuracy,
                                     variance_statistics)
from spatial_bpe.encoder import SpatialEncoder
from spatial_bpe.text import FrozenBPETargets


def test_variance_statistics_known_cases():
    isotropic = torch.cat((torch.eye(4), -torch.eye(4)))
    result = variance_statistics(isotropic)
    assert result['effective_rank'] == pytest.approx(4) and result['total_variance'] == pytest.approx(1)
    assert result['coordinate_variance'].sum() == pytest.approx(1)
    line = torch.arange(6.)[:, None] * torch.ones(1, 3)
    assert variance_statistics(line)['effective_rank'] == pytest.approx(1)
    assert variance_statistics(torch.ones(5, 3))['effective_rank'] == 0  # full collapse


def test_identity_separation_ignores_same_line_pairs():
    vectors = torch.tensor([[1., 0], [0, 1], [1, 0], [0, 1]])
    labels = [dict(text=t, book=b, line=n) for t, b, n in
              (('a', 'A', 0), ('b', 'A', 0), ('a', 'B', 1), ('b', 'B', 1))]
    result = identity_separation(vectors, labels)
    assert result['auc'] == result['auc_across_books'] == 1 and result['same_pairs'] == 2
    assert result['same_text'] == 1 and result['different_text'] == 0


def test_token_accuracy_uses_only_exact_tokens():
    targets = FrozenBPETargets.load('configs/spatial_bpe')
    rows = targets.codebook[[targets.token_to_row[i] for i in targets.encode('ال')['ids']]]
    result = token_accuracy(torch.cat((rows, rows)), [dict(text='ال'), dict(text='كلمةطويلة')], targets)
    assert result['subwords'] == 1 and result['top1'] == 1


def test_boxes_map_to_reading_order_and_perfect_path_scores_one():
    encoder = SpatialEncoder(SpatialBPEConfig())
    geometry = dict(crop=(0, 0, 2048, 100), scale_x=.5)
    boxes = [('اب', 1024, 2048), ('ت', 0, 1024)]  # right box is read first
    assert box_positions(encoder, 1024, 2048, geometry) == (0, 256)
    aligned = dict(geometry=geometry, path=[(0, 64, 0), (100, 256, 1), (256, 512, 2)],
                   encoded=dict(tokens=['ا', 'ب', 'ت']))
    assert localization(encoder, aligned, boxes)[0] == 1
    aligned['path'] = [(256, 300, 0), (300, 400, 1), (400, 512, 2)]
    assert localization(encoder, aligned, boxes)[0] == pytest.approx(1 / 3)


def test_collapse_loss_is_the_exact_loss_of_a_constant_embedding():
    targets = FrozenBPETargets.load('configs/spatial_bpe')
    texts = ['قال الذين امنوا', 'ومن الناس من يقول', 'الله']
    rows = [targets(targets.encode(t)['ids']) for t in texts]
    constant = torch.nn.functional.normalize(torch.stack([r.mean(0) for r in rows]).mean(0), dim=0)
    losses = []
    for row in rows:
        length = 10 * len(row)  # always feasible with segments of up to 20 positions
        costs = (1 - row @ constant).double().expand(1, length, 20, -1)
        losses.append(segmental_loss(costs, torch.rand(1, length) < .3, torch.tensor([len(row)]),
                                     minimum=1, temperature=.1))
    expected = [float((1 - r @ constant).mean()) for r in rows]
    assert [x.item() for x in losses] == pytest.approx(expected, abs=1e-6)
    assert collapse_loss(texts, targets) == pytest.approx(
        np.mean([float((1 - r @ constant).mean()) for r in rows]), abs=1e-6)
