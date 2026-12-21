"""Direct grayscale resize, invertible coordinates and conservative blank detection."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset import xml_crop_bounds

FILTERS = dict(bilinear=Image.Resampling.BILINEAR, bicubic=Image.Resampling.BICUBIC,
               lanczos=Image.Resampling.LANCZOS, box=Image.Resampling.BOX)
MEAN, STD = .449, .226


def load_crop(path, bbox=None, crop='auto'):
    """Grayscale crop at source resolution and its bounds; annotations are never consulted."""
    path = Path(path)
    with Image.open(path) as source:
        size = source.size
        bounds = (0, 0, *size)
        if crop != 'none' and bbox is not None:
            bounds = tuple(map(int, bbox))
        elif crop == 'xml' or (crop == 'auto' and path.parent.name == 'linesImages'):
            bounds = xml_crop_bounds(path, size)
        x0, y0, x1, y1 = bounds
        if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
            raise ValueError(f'Crop {bounds} outside source {size}: {path}')
        return source.crop(bounds).convert('L'), bounds, size


def ink_mask(gray, threshold=.18):
    """Pixels differing from paper tone in either direction, so both polarities work."""
    pixels = np.asarray(gray, dtype=np.float32) / 255.
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    paper = float(np.median(border))
    if abs(paper - .5) < .08:  # ambiguous border tone: use the whole crop
        paper = float(np.median(pixels))
    return np.abs(pixels - paper) > threshold, paper


def blank_positions(gray, length, *, threshold=.18, max_ink_fraction=0., margin=1):
    """[length] bool, physical order: True only where source columns are background."""
    ink, _ = ink_mask(gray, threshold)
    height, width = ink.shape
    cumulative = np.concatenate(([0], np.cumsum(ink.sum(axis=0))))
    edges = np.arange(length + 1) * width / length
    low = np.maximum(0, np.floor(edges[:-1]).astype(int) - margin)
    high = np.minimum(width, np.ceil(edges[1:]).astype(int) + margin)
    fraction = (cumulative[high] - cumulative[low]) / (np.maximum(1, high - low) * height)
    return torch.from_numpy(fraction <= max_ink_fraction)


def prepare_line(path, config, length, bbox=None):
    """Return image [1,H,W], blank mask [T] in physical order, and invertible geometry."""
    gray, bounds, size = load_crop(path, bbox, config.crop)
    resized = gray.resize((config.image_width, config.image_height), FILTERS[config.resample])
    image = torch.from_numpy(np.array(resized, dtype=np.float32) / 255.)[None]
    blank = blank_positions(gray, length, threshold=config.blank_ink_threshold,
                            max_ink_fraction=config.blank_max_ink_fraction,
                            margin=config.blank_margin_pixels)
    width, height = gray.size
    return (image - MEAN) / STD, blank, dict(
        source_size=size, crop=bounds, scale_x=config.image_width / width,
        scale_y=config.image_height / height,
        # >1 means letters are stretched horizontally relative to their height
        aspect_distortion=(config.image_width / width) / (config.image_height / height))


def to_source_x(x, geometry):
    """Resized-image x coordinate to original-image x coordinate."""
    x0, _, x1, _ = geometry['crop']
    return min(x1, max(x0, x0 + x / geometry['scale_x']))


def source_columns(x_start, x_stop, geometry):
    """Whole source columns touched by a resized interval, as a half-open range."""
    return math.floor(to_source_x(x_start, geometry)), math.ceil(to_source_x(x_stop, geometry))
