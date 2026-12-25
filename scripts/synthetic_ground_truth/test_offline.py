import itertools
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from spatial_bpe.text import FrozenBPETargets

from .labels import TEXT, H, W, ground_truth
from .train import line_ce, validation


def test_rtl_mixed_and_repeated():
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[0, -4:] = [2, 255, 1, 3]
    gray = np.where(mask, 0, 255).astype(np.uint8)
    gt = ground_truth(gray, mask, [5, 7, 5])
    assert gt["column_vocab"][0, 5] == 1
    assert gt["column_vocab"][1, 7] == 1
    assert gt["column_mass"][1] == 255
    assert gt["window_mass"][1:].sum() == 0
    assert gt["window_vocab"][0, 5] == pytest.approx(2 / 3)
    np.testing.assert_allclose(gt["window_occ"][0], [1 / 3] * 3)


def test_ce_ignores_blank_and_handles_mixed_labels():
    logits = torch.tensor([[[0.0, 1.0], [2.0, 3.0]]], requires_grad=True)
    y = torch.tensor([[[0.25, 0.75], [0.0, 0.0]]])
    value = line_ce(logits, y)
    assert value.item() == pytest.approx(np.log1p(np.exp(1.0)) - 0.75)
    value.mean().backward()
    assert logits.grad[0, 1].abs().sum() == 0
    assert logits.grad[0, 0].abs().sum() > 0
    with pytest.raises(ValueError):
        line_ce(logits, torch.zeros_like(y))


def test_no_font_or_spacing_leakage():
    assert validation({"font": 0, "text": "بيت جميل"}) == validation({"font": 1, "text": "بيتجميل"})


@pytest.fixture
def font():
    pytest.importorskip("uharfbuzz")
    pytest.importorskip("freetype")
    from .render import Renderer

    path = Path(
        os.getenv("TEST_ARABIC_FONT", "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf")
    )
    if not path.is_file():
        pytest.skip("set TEST_ARABIC_FONT to an Arabic TTF")
    return Renderer(path)


def test_joined_arabic_and_repeated_text(font):
    e = FrozenBPETargets.load(TEXT).encode("سلام سلام")
    im, mask, glyphs = font.render(e["text"], e["offsets"])
    assert all(g[0] > 0 for g in glyphs)
    assert all(left[1] >= right[1] for left, right in itertools.pairwise(glyphs))
    assert np.array_equal(im < 255, mask != 0)
    assert np.mean(np.where(mask == 1)[1]) > np.mean(np.where(mask == len(e["ids"]))[1])


@pytest.mark.parametrize("bad", ["□", "�", "X"])
def test_reject_placeholders_before_rasterization(font, bad):
    with pytest.raises(ValueError, match="unsupported"):
        font.render("ب" + bad, [(0, 1), (1, 2)])
