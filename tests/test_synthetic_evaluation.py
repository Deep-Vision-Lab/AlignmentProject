import numpy as np
import torch
from PIL import Image

from notebooks.synthetic_evaluation import evenly_spaced, prepare_image
from spatial_bpe.config import experiment
from spatial_bpe.images import MEAN, STD


def test_white_paper_survives_a_dark_frame(tmp_path):
    """The frame covers the whole border, so a border-based paper tone would be the frame's."""
    page = np.full((100, 800), 60, np.uint8)      # dark frame
    page[6:-6, 20:-20] = 150                      # gray paper
    page[40:60, 300:320] = 20                     # one stroke of ink
    path = tmp_path / 'line.png'
    Image.fromarray(page).save(path)
    config = experiment('E0')
    raw, blank, _ = prepare_image(path, config, 512)
    white, white_blank, _ = prepare_image(path, config, 512, white_paper=True)
    pixels = white[0] * STD + MEAN
    assert pixels[64, 600] == 1 and pixels[64, 396] < .1
    assert raw[0, 64, 600] * STD + MEAN < .6
    assert torch.equal(blank, white_blank)


def test_evenly_spaced_covers_both_ends():
    assert evenly_spaced(list(range(10)), 4) == [0, 3, 6, 9]
    assert evenly_spaced([1, 2], 5) == evenly_spaced([1, 2], 0) == [1, 2]
