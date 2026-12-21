import ast
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from spatial_bpe.matching import MatchSettings, match_lines
from spatial_bpe.segments import segment_sums

ROOT = Path(__file__).resolve().parents[1]


def embed(features, low, high):
    return F.normalize(segment_sums(features[None], low, high)[0], dim=-1, eps=1e-8)


def reference(a, b, blank_a, blank_b, s):
    """Direct transcription of the recurrence with plain loops."""
    ta, tb, n = len(a), len(b), s.segment_max - s.segment_min + 1
    inside = [[-math.inf] * (tb + 1) for _ in range(ta + 1)]
    outside = [[0.] * (tb + 1) for _ in range(ta + 1)]
    gap = lambda blank: s.blank_gap_cost if blank else s.gap_cost
    for i in range(1, ta + 1):
        for j in range(1, tb + 1):
            best = max(inside[i - 1][j] - gap(blank_a[i - 1]), inside[i][j - 1] - gap(blank_b[j - 1]))
            for d in range(s.segment_min, min(s.segment_max, i) + 1):
                for e in range(s.segment_min, min(s.segment_max, j) + 1):
                    cosine = float(a[i - 1, d - s.segment_min] @ b[j - 1, e - s.segment_min])
                    base = max(inside[i - d][j - e], outside[i - d][j - e] - s.region_penalty)
                    best = max(best, base + (cosine - s.similarity_threshold) * (d + e) / 2 - s.segment_penalty)
            inside[i][j] = best
            outside[i][j] = max(outside[i - 1][j], outside[i][j - 1], best)
    return outside[ta][tb]


@pytest.mark.parametrize('seed', range(8))
@pytest.mark.parametrize('bounds', [(1, 3), (2, 4)])
def test_score_equals_naive_reference(seed, bounds):
    torch.manual_seed(seed)
    shared = torch.randn(6, 5)
    a = torch.cat((torch.randn(3, 5), shared, torch.randn(4, 5)))
    b = torch.cat((torch.randn(5, 5), shared + .1 * torch.randn(6, 5)))
    s = MatchSettings(similarity_threshold=.3, segment_penalty=.1, region_penalty=.5, gap_cost=.3,
                      segment_min=bounds[0], segment_max=bounds[1])
    ea, eb = embed(a, *bounds), embed(b, *bounds)
    blank_a, blank_b = torch.rand(13) < .3, torch.rand(11) < .3
    result = match_lines(ea, eb, blank_a, blank_b, s)
    assert result.score == pytest.approx(reference(ea, eb, blank_a, blank_b, s), abs=1e-4)
    # The traced regions account for the whole score, are disjoint and are monotonic.
    assert sum(r['score'] - s.region_penalty for r in result.regions) == pytest.approx(result.score, abs=1e-4)
    for left, right in zip(result.regions, result.regions[1:]):
        assert left['a'][1] <= right['a'][0] and left['b'][1] <= right['b'][0]
    for region in result.regions:
        gain = 0.
        for a0, a1, b0, b1, cosine in region['segments']:
            gain += (cosine - s.similarity_threshold) * (a1 - a0 + b1 - b0) / 2 - s.segment_penalty
        for previous, current in zip(region['segments'], region['segments'][1:]):
            for blank, x, y in ((blank_a, previous[1], current[0]), (blank_b, previous[3], current[2])):
                gain -= sum(s.blank_gap_cost if blank[p] else s.gap_cost for p in range(x, y))
        assert gain == pytest.approx(region['score'], abs=1e-4)


def make_line(tokens, widths, book, noise=0.):
    rows = torch.cat([book[t][None].expand(w, -1) for t, w in zip(tokens, widths)])
    return rows + noise * torch.randn_like(rows)


def test_finds_shared_text_with_different_letter_widths():
    torch.manual_seed(0)
    book = torch.linalg.qr(torch.randn(16, 16))[0]
    a = make_line([1, 2, 3, 4, 5, 6], [8, 6, 10, 7, 9, 8], book, .02)
    b = make_line([9, 3, 4, 5, 10], [12, 5, 14, 6, 11], book, .02)
    s = MatchSettings(segment_max=16)
    none = lambda x: torch.zeros(len(x), dtype=torch.bool)
    result = match_lines(embed(a, 1, 16), embed(b, 1, 16), none(a), none(b), s)
    assert len(result.regions) == 1
    region = result.regions[0]
    assert all(abs(x - y) <= 4 for x, y in zip(region['a'] + region['b'], (14, 40, 12, 37)))


def test_unrelated_lines_give_no_region():
    book = torch.linalg.qr(torch.randn(16, 16))[0]
    a, b = make_line([1, 2, 3], [9, 9, 9], book), make_line([4, 5, 6], [9, 9, 9], book)
    none = torch.zeros(27, dtype=torch.bool)
    result = match_lines(embed(a, 1, 16), embed(b, 1, 16), none, none, MatchSettings(segment_max=16))
    assert result.score == 0 and result.regions == []


def test_two_regions_around_an_unmatched_middle():
    book = torch.linalg.qr(torch.randn(16, 16))[0]
    a = make_line([1, 2, 7, 8, 3, 4], [10] * 6, book)
    b = make_line([1, 2, 9, 10, 11, 3, 4], [10] * 7, book)
    none = lambda x: torch.zeros(len(x), dtype=torch.bool)
    result = match_lines(embed(a, 1, 16), embed(b, 1, 16), none(a), none(b), MatchSettings(segment_max=16))
    expected = [((0, 20), (0, 20)), ((40, 60), (50, 70))]
    assert len(result.regions) == 2
    for region, spans in zip(result.regions, expected):  # edges may absorb a few stray positions
        assert all(abs(x - y) <= 4 for got, want in zip((region['a'], region['b']), spans)
                   for x, y in zip(got, want))


def test_package_imports_no_prohibited_component_and_matching_sees_no_text():
    banned = {'model', 'cnn_encoder', 'losses', 'font_adversarial', 'train', 'evaluate', 'evaluation_utils',
              'transformers', 'torchvision'}
    imports = {}
    for path in (ROOT / 'spatial_bpe').glob('*.py'):
        names = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module)
        imports[path.stem] = names
        assert not {name.split('.')[0] for name in names} & banned, path
    for module in ('matching', 'segments', 'encoder', 'images', 'geometry'):
        assert not {'spatial_bpe.text', 'text_embedding', 'tokenizers'} & imports[module]
