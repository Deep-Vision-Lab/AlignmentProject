"""Exact coordinates of CNN features inside windows and on the full resized line.

An output index `o` of stacked convolutions with total stride S sees input pixels
[o*S - P, o*S - P + R - 1], where P is accumulated padding and R the receptive field.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from window_geometry import window_starts


def convolution_arithmetic(length, kernel, strides):
    """Return (output length, total stride, accumulated left padding, receptive field)."""
    padding = kernel // 2
    total, left, field = 1, 0, 1
    for stride in strides:
        length = (length + 2 * padding - kernel) // stride + 1
        if length < 1:
            raise ValueError('The CNN reduces a window to nothing')
        left += padding * total
        field += (kernel - 1) * total
        total *= stride
    return length, total, left, field


@dataclass(frozen=True)
class FeatureGeometry:
    starts: tuple              # left pixel of every window, physical left-to-right
    height: int                # feature rows
    per_window: int            # feature columns in one window
    stride: int                # pixels per global feature position
    length: int                # T, global feature positions per line
    index: torch.Tensor        # [W, per_window] global position of each window feature
    clean: torch.Tensor        # [W, per_window] free of artificial window-edge padding
    channels: int

    @property
    def feature_dim(self):
        return self.channels * self.height

    def pixel_span(self, start, stop):
        """Resized-image pixels [x0, x1) owned by physical positions [start, stop)."""
        return start * self.stride, stop * self.stride


def feature_geometry(config):
    starts = window_starts(config.image_width, config.window_width, config.window_stride)
    width, stride, left, field = convolution_arithmetic(
        config.window_width, config.cnn_kernel, config.cnn_strides)
    height = convolution_arithmetic(config.image_height, config.cnn_kernel, config.cnn_strides)[0]
    if config.window_stride % stride or width * stride != config.window_width:
        raise ValueError(f'CNN stride {stride} must divide the window width and window stride exactly')
    start = torch.tensor(starts)[:, None]
    low = start + torch.arange(width)[None] * stride - left
    high = low + field - 1
    # Padding beyond the true image edge is unavoidable; padding at internal edges is artificial.
    left_ok = (low >= start) | (start == 0)
    right_ok = (high < start + config.window_width) | (start + config.window_width == config.image_width)
    index = start // stride + torch.arange(width)[None]
    length = config.image_width // stride
    if not torch.equal(torch.unique(index), torch.arange(length)):
        raise ValueError('Windows do not cover every feature position')
    return FeatureGeometry(tuple(starts), height, width, stride, length, index,
                           left_ok & right_ok, config.cnn_channels)


def reconciliation_weights(geometry, mode='clean_mean'):
    """Averaging weights [W, per_window]; they sum to 1 at every global position."""
    weight = torch.ones(geometry.index.shape, dtype=torch.float64)
    flat = geometry.index.flatten()
    if mode == 'clean_mean':
        clean = geometry.clean.double()
        has_clean = torch.zeros(geometry.length, dtype=torch.float64).index_add_(0, flat, clean.flatten()) > 0
        weight = torch.where(has_clean[geometry.index], clean, weight)
    elif mode != 'mean':
        raise ValueError('Unknown reconciliation mode')
    total = torch.zeros(geometry.length, dtype=torch.float64).index_add_(0, flat, weight.flatten())
    return (weight / total[geometry.index]).float()
