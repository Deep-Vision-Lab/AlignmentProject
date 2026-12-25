"""Offline shaping only. Render whole lines, including Arabic joining across BPE boundaries.

The line is composed as binary ink at EM pixels, where every pixel has an exact owner, and then
reduced ONCE to the training frame. Glyphs are never resized one by one: that leaves seams.
"""

import hashlib
import itertools
import unicodedata
from pathlib import Path

import cv2
import freetype as ft
import numpy as np
import uharfbuzz as hb

from .labels import AMBIGUOUS, H, W

cv2.setNumThreads(1)  # generation already uses one process per core
EM = 256
MARGIN_X, MARGIN_Y = 8, 6
OWNER_SHARE = 0.9  # a pixel belongs to a token only if it supplies at least this share of the ink
RIGHT_JOINING = set("آأؤإاةدذرزو")  # these connect to the previous letter only
NON_JOINING = set("ء")


def joined(text, i):
    """Whether letters i and i+1 must be connected."""
    a, b = text[i], text[i + 1]
    return " " not in (a, b) and a not in RIGHT_JOINING | NON_JOINING and b not in NON_JOINING


def area_reduce(pixels, target, axis, start=0, size=None):
    """Average along one axis by exact overlap with `target` equal cells.

    `pixels` may be the slice beginning at `start` of an axis of length `size`; outside it is zero.
    """
    values = np.moveaxis(np.asarray(pixels, np.float64), axis, 0)
    count = len(values)
    size = count if size is None else size
    total = np.concatenate((np.zeros((1, *values.shape[1:])), values.cumsum(0)))
    edges = np.clip(np.arange(target + 1) * size / target - start, 0, count)
    whole = np.minimum(edges.astype(int), count - 1)
    at_edge = total[whole] + (edges - whole)[:, None] * values[whole]
    return np.moveaxis(np.diff(at_edge, axis=0) * target / size, 0, axis)


class Renderer:
    def __init__(self, path, pixels=EM):
        self.path = Path(path)
        data = self.path.read_bytes()
        self.sha = hashlib.sha256(data).hexdigest()
        self.face = ft.Face(str(path))
        self.face.set_pixel_sizes(0, pixels)
        self.font = hb.Font(hb.Face(data))
        self.font.scale = (pixels * 64, pixels * 64)
        self.cache = {}
        self.missing = self.raster(0)[2]

    def raster(self, gid):
        if gid not in self.cache:
            self.face.load_glyph(gid, ft.FT_LOAD_RENDER | ft.FT_LOAD_NO_HINTING)
            g = self.face.glyph
            b = g.bitmap
            if b.pitch < 0:
                raise ValueError("negative bitmap pitch")
            data = np.asarray(b.buffer, dtype=np.uint8).reshape(b.rows, b.pitch)[:, : b.width]
            self.cache[gid] = g.bitmap_left, g.bitmap_top, data >= 128
        return self.cache[gid]

    def shape(self, text):
        """Glyphs in visual order (left to right): [gid, char start, char stop, x, y, advance], 26.6 units."""
        for c in text:
            if c != " " and not unicodedata.name(c, "").startswith("ARABIC LETTER"):
                raise ValueError("unsupported codepoint")
            if not self.face.get_char_index(ord(c)):
                raise ValueError("character missing from font")
        buf = hb.Buffer()
        buf.add_codepoints(list(map(ord, text)))
        buf.direction, buf.script, buf.language = "rtl", "arab", "ar"
        hb.shape(self.font, buf)
        infos = buf.glyph_infos
        starts = sorted({g.cluster for g in infos}) + [len(text)]
        ends = dict(itertools.pairwise(starts))
        if starts[0] != 0 or any(a.cluster < b.cluster for a, b in itertools.pairwise(infos)):
            raise ValueError("clusters are not in right-to-left order")
        pen, result = 0, []
        for g, p in zip(infos, buf.glyph_positions):
            if not g.codepoint:
                raise ValueError("missing glyph")
            result.append([g.codepoint, g.cluster, ends[g.cluster], pen + p.x_offset, -p.y_offset, p.x_advance])
            pen += p.x_advance
        return result

    def compose(self, text):
        """Binary line at EM pixels: (ink, [(x, y, bitmap, glyph)]), tightly cropped."""
        items = []
        for glyph in self.shape(text):
            left, top, pix = self.raster(glyph[0])
            if not pix.any():
                continue
            if np.array_equal(pix, self.missing):
                raise ValueError("glyph equals .notdef")
            items.append((round(glyph[3] / 64) + left, round(glyph[4] / 64) - top, pix, glyph))
        if not items:
            raise ValueError("empty line")
        x0, y0 = min(i[0] for i in items), min(i[1] for i in items)
        items = [(x - x0, y - y0, pix, glyph) for x, y, pix, glyph in items]
        ink = np.zeros((max(y + p.shape[0] for _, y, p, _ in items),
                        max(x + p.shape[1] for x, _, p, _ in items)), bool)
        for x, y, pix, _ in items:
            ink[y : y + pix.shape[0], x : x + pix.shape[1]] |= pix
        return ink, items

    @staticmethod
    def check_joining(text, ink, items):
        """Every letter has ink, and letters that must connect share a connected component."""
        _, labels = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
        touched = [set() for _ in text]
        for x, y, pix, (_, a, b, *_rest) in items:
            found = np.unique(labels[y : y + pix.shape[0], x : x + pix.shape[1]][pix]).tolist()
            for i in range(a, b):
                touched[i].update(found)
        if any(c != " " and not t for c, t in zip(text, touched)):
            raise ValueError("letter without ink")
        for i in range(len(text) - 1):
            if joined(text, i) and not touched[i] & touched[i + 1]:
                raise ValueError("disconnected letters")

    def render(self, text, offsets):
        """Return dict(gray, owner, glyphs, boxes). `offsets` are token character spans in reading order."""
        n = len(offsets)
        if not text or not 0 < n < AMBIGUOUS:
            raise ValueError("invalid occurrence count")
        ink, items = self.compose(text)
        self.check_joining(text, ink, items)
        height, width = ink.shape
        # Fit the same 1024 x 128 frame as real data, whose crops are also stretched to it.
        w = min(W - 2 * MARGIN_X, round(width * (H - 2 * MARGIN_Y) / height * 1.25))
        h = min(H - 2 * MARGIN_Y, round(height * (W - 2 * MARGIN_X) / width * 1.8))
        if w < 16 or h < 28:
            raise ValueError("unreadable scale")
        dx, dy = (W - w) // 2, (H - h) // 2

        owner = np.zeros(ink.shape, np.uint8)
        glyphs, spans = [], [[width, 0] for _ in range(n)]
        for x, y, pix, (gid, a, b, px, py, advance) in items:
            owners = [j + 1 for j, (start, stop) in enumerate(offsets) if start < b and a < stop]
            if not owners:
                raise ValueError("unassigned glyph")
            # One glyph for letters of several tokens cannot be divided reliably.
            k = owners[0] if len(owners) == 1 else AMBIGUOUS
            region = owner[y : y + pix.shape[0], x : x + pix.shape[1]]
            clash = pix & (region != 0) & (region != k)
            region[pix] = k
            region[clash] = AMBIGUOUS
            for j in owners:
                spans[j - 1] = [min(spans[j - 1][0], x), max(spans[j - 1][1], x + pix.shape[1])]
            glyphs.append([gid, a, b, k,
                           dx + int(x * w / width), dy + int(y * h / height),
                           dx + int(np.ceil((x + pix.shape[1]) * w / width)),
                           dy + int(np.ceil((y + pix.shape[0]) * h / height)), px, py, advance])
        if any(stop <= start for start, stop in spans):
            raise ValueError("token without a glyph")

        coverage = area_reduce(area_reduce(ink, h, 0), w, 1)
        level = np.rint(255 * coverage).astype(np.uint8)
        final = np.where(level > 0, AMBIGUOUS, 0).astype(np.uint8)
        boxes = []
        for k, (start, stop) in enumerate(spans, 1):
            mine = area_reduce(owner[:, start:stop] == k, h, 0)
            share = area_reduce(mine, w, 1, start, width)
            final[(level > 0) & (share >= OWNER_SHARE * coverage)] = k
            # Boxes cover the token's own glyphs, and shared ones when it has no others.
            own = [g for g in glyphs if g[3] == k] or [
                g for g in glyphs if g[1] < offsets[k - 1][1] and offsets[k - 1][0] < g[2]]
            boxes.append([min(g[4] for g in own), min(g[5] for g in own),
                          max(g[6] for g in own), max(g[7] for g in own)])
        gray, mask = np.full((H, W), 255, np.uint8), np.zeros((H, W), np.uint8)
        gray[dy : dy + h, dx : dx + w] = 255 - level
        mask[dy : dy + h, dx : dx + w] = final
        if not ((mask > 0) & (mask < AMBIGUOUS)).any():
            raise ValueError("no labeled ink")
        return dict(gray=gray, owner=mask, glyphs=glyphs, boxes=boxes)
