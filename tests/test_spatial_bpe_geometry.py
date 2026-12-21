import numpy as np
import pytest
import torch
from PIL import Image

from spatial_bpe.config import SpatialBPEConfig, experiment
from spatial_bpe.encoder import Reconciler, SpatialCNN, columns, extract_windows, restore_spatial
from spatial_bpe.geometry import feature_geometry, reconciliation_weights
from spatial_bpe.images import blank_positions, prepare_line, source_columns, to_source_x


def run_cnn(config, images):
    torch.manual_seed(0)
    cnn = SpatialCNN(config.cnn_channels, config.cnn_kernel, config.cnn_strides).double()
    windows = extract_windows(images, config.window_width, config.window_stride)
    b, n = windows.shape[:2]
    return cnn, windows, cnn(windows.flatten(0, 1)).unflatten(0, (b, n))


def test_default_shapes_are_derived():
    config, images = SpatialBPEConfig(), torch.randn(2, 1, 128, 1024, dtype=torch.float64)
    geometry = feature_geometry(config)
    _, windows, features = run_cnn(config, images)
    assert windows.shape == (2, 63, 1, 128, 32) and features.shape == (2, 63, 8, 64, 16)
    spatial = Reconciler(geometry, 'clean_mean').double()(features)
    assert spatial.shape == (2, 8, 64, 512) and columns(spatial).shape == (2, 512, 512)
    assert torch.equal(restore_spatial(columns(spatial), 8), spatial)


@pytest.mark.parametrize('name,dim,length,maximum,radius', [
    ('E0', 512, 512, 64, 16), ('E1', 256, 512, 64, 16), ('E2', 1024, 512, 64, 16),
    ('E3', 1024, 1024, 128, 32), ('E4', 512, 512, 64, 16)])
def test_experiment_dimensions(name, dim, length, maximum, radius):
    config = experiment(name)
    geometry = feature_geometry(config)
    assert (geometry.feature_dim, geometry.length) == (dim, length)
    assert (config.segment_max, config.attention_radius) == (maximum, radius)


def test_window_counts_and_overlap():
    overlap = feature_geometry(SpatialBPEConfig())
    assert len(overlap.starts) == 63 and torch.equal(overlap.index[0, 8:], overlap.index[1, :8])
    assert len(feature_geometry(SpatialBPEConfig(window_stride=32)).starts) == 32


@pytest.mark.parametrize('strides', [(2,), (1,), (2, 1), (2, 2)])
def test_overlapping_windows_equal_one_full_line_convolution(strides):
    config = SpatialBPEConfig(cnn_strides=strides)
    images = torch.randn(1, 1, 128, 1024, dtype=torch.float64)
    cnn, _, features = run_cnn(config, images)
    spatial = Reconciler(feature_geometry(config), 'clean_mean').double()(features)
    # float32 weights limit agreement; every weight here is 1 or an exact binary fraction or 1/3
    torch.testing.assert_close(spatial, cnn(images), atol=1e-6, rtol=1e-6)


def test_plain_mean_and_nonoverlapping_windows_keep_edge_artifacts():
    images = torch.randn(1, 1, 128, 1024, dtype=torch.float64)
    for config, expected in ((SpatialBPEConfig(reconcile='mean'), torch.arange(8, 497, 8)),
                             (SpatialBPEConfig(window_stride=32), torch.arange(16, 512, 16))):
        cnn, _, features = run_cnn(config, images)
        spatial = Reconciler(feature_geometry(config), config.reconcile).double()(features)
        wrong = ((spatial - cnn(images)).abs().amax((0, 1, 2)) > 1e-5).nonzero().flatten()
        assert torch.equal(wrong, expected)


@pytest.mark.parametrize('mode', ['clean_mean', 'mean'])
def test_weights_sum_to_one(mode):
    for config in (SpatialBPEConfig(), SpatialBPEConfig(window_stride=32), experiment('E4')):
        geometry = feature_geometry(config)
        total = torch.zeros(geometry.length).index_add_(
            0, geometry.index.flatten(), reconciliation_weights(geometry, mode).flatten())
        torch.testing.assert_close(total, torch.ones(geometry.length))


def test_incompatible_geometry_is_rejected():
    with pytest.raises(ValueError):
        SpatialBPEConfig(window_stride=48)
    with pytest.raises(ValueError):
        feature_geometry(SpatialBPEConfig(cnn_strides=(2, 2, 2, 2, 2)))  # stride 32 > window stride 16


@pytest.mark.parametrize('inverted', [False, True])
def test_blanks_only_on_background_for_both_polarities(inverted):
    pixels = np.full((60, 2048), 230, np.uint8)
    pixels[20:40, 400:800] = 20
    pixels[30, 1500] = 20  # a single dot-sized pixel must block blanking
    if inverted:
        pixels = 255 - pixels
    blank = blank_positions(Image.fromarray(pixels), 512).numpy()
    ink = np.zeros(512, bool)
    ink[99:201] = True           # columns 400..799 plus the one-pixel margin
    ink[1500 // 4] = True        # position 375 owns source columns 1500..1503
    ink[374] = True              # its margin reaches column 1500
    assert np.array_equal(blank, ~ink)


def test_resize_is_direct_grayscale_and_invertible(tmp_path):
    path = tmp_path / 'line.png'
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (90, 1500, 3), np.uint8)).save(path)
    image, blank, geometry = prepare_line(path, SpatialBPEConfig(), 512)
    assert image.shape == (1, 128, 1024) and blank.shape == (512,)
    assert geometry['source_size'] == (1500, 90) and to_source_x(1024, geometry) == 1500
    assert source_columns(0, 1024, geometry) == (0, 1500)
    assert geometry['aspect_distortion'] == pytest.approx((1024 / 1500) / (128 / 90))
    _, _, cropped = prepare_line(path, SpatialBPEConfig(), 512, bbox=(100, 0, 612, 90))
    assert to_source_x(512, cropped) == 100 + 256
