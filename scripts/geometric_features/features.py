"""Eight geometrical maps of one complete resized line, [8,128,1024], same grid as the image.

Everything is computed from the grayscale line alone: no masks, glyph metadata, text or letter
segmentation, so synthetic training images and real manuscripts go through the same function.
Coordinates are physical (x to the right, y down); reading order is applied later by the encoder.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy import ndimage

VERSION = "geometry8_v1"
CHANNELS = ("skeleton", "distance", "orientation_cos2", "orientation_sin2", "curvature", "endpoints",
            "junctions", "components")
SIGNED = (2, 3)  # range [-1,1]; every other channel is in [0,1]
SCALE = 127  # stored as int8 = round(value * 127)
NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
EIGHT = np.ones((3, 3), int)


@dataclass(frozen=True)
class GeometrySettings:
    min_contrast: float = 0.18      # darkness below this is paper (the baseline's blank threshold)
    min_component_area: int = 4     # smaller ink components are treated as noise and removed
    distance_sigma: float = 3.0     # pixels
    gradient_sigma: float = 1.0     # structure tensor derivative and integration scales
    tensor_sigma: float = 3.0
    min_coherence: float = 0.2      # less anisotropic ink has no reliable orientation
    curvature_step: int = 6         # path pixels on each side used for the two tangents
    curvature_smooth: int = 5       # moving average on path coordinates, removes pixel staircases
    spur_length: int = 4            # side branches up to this many pixels are thinning artefacts
    min_endpoint_component: int = 5  # skeleton pixels; smaller components (dots) get no endpoints
    heatmap_sigma: float = 2.0      # endpoint and junction blobs
    dot_max_side: int = 24          # a detached component this small in both sides ...
    dot_max_area: int = 320         # ... and in area is a dot or small-mark candidate

    def to_dict(self):
        return asdict(self)


def binarize(gray, settings):
    """uint8 [H,W] -> bool ink. Either polarity; grey paper is handled by the Otsu threshold."""
    pixels = gray.astype(np.float32) / 255.0
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    paper = float(np.median(border))
    if abs(paper - 0.5) < 0.08:
        paper = float(np.median(pixels))
    darkness = np.abs(pixels - paper)
    if darkness.max() <= settings.min_contrast:
        return np.zeros(gray.shape, bool)
    scaled = np.round(darkness * 255).astype(np.uint8)
    otsu, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = darkness > max(otsu / 255.0, settings.min_contrast)
    labels, count = ndimage.label(ink, EIGHT)
    if count:
        areas = np.bincount(labels.ravel())
        ink = ink & (areas[labels] >= settings.min_component_area)
    return ink


def thin(ink):
    """One-pixel skeleton. Every ink component keeps at least one pixel (thinning can erase 2x2 dots)."""
    if not ink.any():
        return ink.copy()
    skeleton = cv2.ximgproc.thinning(ink.astype(np.uint8) * 255, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN) > 0
    skeleton &= ink
    labels, count = ndimage.label(ink, EIGHT)
    kept = np.zeros(count + 1, bool)
    kept[labels[skeleton]] = True
    lost = np.nonzero(~kept[1:])[0] + 1
    if len(lost):
        depth = ndimage.distance_transform_edt(np.pad(ink, 1))[1:-1, 1:-1]
        for y, x in ndimage.maximum_position(depth, labels, lost):
            skeleton[int(y), int(x)] = True
    return skeleton


def graph(skeleton):
    """Adjacency of skeleton pixels. A diagonal link is dropped when a 4-connected corner exists."""
    points = set(zip(*(c.tolist() for c in np.nonzero(skeleton))))
    links = {}
    for y, x in points:
        near = []
        for dy, dx in NEIGHBOURS:
            q = (y + dy, x + dx)
            if q in points and not (dy and dx and ((y + dy, x) in points or (y, x + dx) in points)):
                near.append(q)
        links[(y, x)] = near
    return links


def chains(links, junctions):
    """Maximal paths through non-junction pixels: (pixels, closed, start_junction, end_junction)."""
    plain = {p: [q for q in near if q not in junctions] for p, near in links.items() if p not in junctions}
    seen, result = set(), []
    order = sorted(plain, key=lambda p: (len(plain[p]) == 2, p))  # open ends first, then cycles
    for start in order:
        if start in seen:
            continue
        path, here = [start], start
        seen.add(start)
        while True:
            ahead = [q for q in plain[here] if q not in seen]
            if not ahead:
                break
            here = ahead[0]
            seen.add(here)
            path.append(here)
        closed = len(path) > 2 and path[0] in plain[path[-1]]
        ends = [next((q for q in links[p] if q in junctions), None) for p in (path[0], path[-1])]
        if len(path) == 1:
            near = [q for q in links[path[0]] if q in junctions]
            ends = [near[0] if near else None, near[1] if len(near) > 1 else None]
        result.append((path, closed, *ends))
    return result


def prune(skeleton, settings):
    """Remove short side branches ending freely next to a junction."""
    skeleton = skeleton.copy()
    links = graph(skeleton)
    junctions = {p for p, near in links.items() if len(near) >= 3}
    for path, _, a, b in chains(links, junctions):
        free = [len(links[p]) <= 1 for p in (path[0], path[-1])]
        attached = (a is not None) != (b is not None)
        if attached and any(free) and len(path) <= settings.spur_length:
            for p in path:
                skeleton[p] = False
    return skeleton


def curvature_of(path, closed, settings):
    """Turning angle between the two tangents, 0 straight to 1 for a right angle or sharper."""
    step, n = settings.curvature_step, len(path)
    values = np.zeros(n)
    if n < 2 * step + 1:
        return values
    points = ndimage.uniform_filter1d(np.array(path, float), settings.curvature_smooth, axis=0,
                                      mode="wrap" if closed else "nearest")
    index = np.arange(n) if closed else np.arange(step, n - step)
    before = points[index] - points[(index - step) % n]
    after = points[(index + step) % n] - points[index]
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    angle = np.abs(np.arctan2(cross, (before * after).sum(1)))
    values[index] = np.minimum(angle / (np.pi / 2), 1.0)
    return values


def blobs(shape, centres, sigma):
    """Gaussian bumps of height 1, combined by maximum."""
    result = np.zeros(shape, np.float32)
    radius = int(np.ceil(3 * sigma))
    for y, x in centres:
        y0, y1 = max(0, int(y) - radius), min(shape[0], int(y) + radius + 1)
        x0, x1 = max(0, int(x) - radius), min(shape[1], int(x) + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        bump = np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma**2))
        np.maximum(result[y0:y1, x0:x1], bump, out=result[y0:y1, x0:x1])
    return result


def orientation(ink, settings):
    """cos(2t), sin(2t) of the stroke direction t (image axes, y down), weighted by coherence.

    Doubled angles make a direction and its reverse identical. The structure tensor's main axis is
    ACROSS the stroke, which in doubled angles is a sign change.
    """
    soft = ink.astype(np.float32)
    gx = ndimage.gaussian_filter(soft, settings.gradient_sigma, order=(0, 1))
    gy = ndimage.gaussian_filter(soft, settings.gradient_sigma, order=(1, 0))
    jxx, jyy, jxy = (ndimage.gaussian_filter(v, settings.tensor_sigma) for v in (gx * gx, gy * gy, gx * gy))
    difference, double = jxx - jyy, 2 * jxy
    energy = jxx + jyy
    magnitude = np.hypot(difference, double)
    coherence = magnitude / np.maximum(energy, 1e-12)
    reliable = ink & (coherence >= settings.min_coherence) & (energy > 1e-8)
    scale = np.where(reliable, np.minimum(coherence, 1.0) / np.maximum(magnitude, 1e-12), 0.0)
    return (-difference * scale).astype(np.float32), (-double * scale).astype(np.float32)


def extract(gray, settings=GeometrySettings(), return_info=False):
    """uint8 grayscale [H,W] -> float32 [8,H,W] in the order of CHANNELS."""
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.dtype != np.uint8 or min(gray.shape) < 3:
        raise ValueError(f"Expected a uint8 grayscale line image, got {gray.dtype} {gray.shape}")
    out = np.zeros((len(CHANNELS), *gray.shape), np.float32)
    ink = binarize(gray, settings)
    info = dict(ink_pixels=int(ink.sum()), components=0, skeleton_pixels=0, endpoints=0, junctions=0, dots=0)
    if not ink.any():
        return (out, ink, info) if return_info else out
    skeleton = prune(thin(ink), settings)
    out[0] = skeleton
    distance = ndimage.distance_transform_edt(~skeleton)
    out[1] = np.exp(-(distance**2) / (2 * settings.distance_sigma**2))
    out[2], out[3] = orientation(ink, settings)

    links = graph(skeleton)
    branching = {p for p, near in links.items() if len(near) >= 3}
    for path, closed, _, _ in chains(links, branching):
        for p, value in zip(path, curvature_of(path, closed, settings)):
            out[4][p] = value
    out[4] = ndimage.grey_dilation(out[4], size=(3, 3))

    labels, count = ndimage.label(ink, EIGHT)
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    small = np.zeros(count + 1, bool)
    for k, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        side = max(ys.stop - ys.start, xs.stop - xs.start)
        small[k] = side <= settings.dot_max_side and areas[k] <= settings.dot_max_area
    out[7] = small[labels] & ink

    skeleton_labels, _ = ndimage.label(skeleton, EIGHT)
    sizes = np.bincount(skeleton_labels.ravel())
    ends = [p for p, near in links.items()  # dots and specks have no stroke ends
            if len(near) == 1 and not small[labels[p]]
            and sizes[skeleton_labels[p]] >= settings.min_endpoint_component]
    out[5] = blobs(gray.shape, ends, settings.heatmap_sigma)

    centres = []
    if branching:  # neighbouring junction pixels are one junction
        mask = np.zeros(gray.shape, bool)
        mask[tuple(np.array(list(branching)).T)] = True
        groups, clusters = ndimage.label(ndimage.binary_dilation(mask, EIGHT, iterations=2), EIGHT)
        centres = ndimage.center_of_mass(mask, groups, range(1, clusters + 1))
    out[6] = blobs(gray.shape, centres, settings.heatmap_sigma)

    info.update(components=count, skeleton_pixels=int(skeleton.sum()), endpoints=len(ends),
                junctions=len(centres), dots=int(small.sum()))
    return (out, ink, info) if return_info else out


def quantize(maps):
    return np.round(np.clip(maps, -1, 1) * SCALE).astype(np.int8)


def dequantize(stored):
    return stored.astype(np.float32) / SCALE
