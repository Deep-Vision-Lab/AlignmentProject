"""Offline shaping only. Render whole lines, including Arabic joining across BPE boundaries."""

import hashlib
import itertools
import unicodedata
from pathlib import Path

import freetype as ft
import numpy as np
import uharfbuzz as hb
from PIL import Image

from .labels import H, W


class Renderer:
    def __init__(self, path, pixels=96):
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
            self.cache[gid] = g.bitmap_left, g.bitmap_top, data.copy()
        return self.cache[gid]

    def render(self, text, offsets):
        if not text or len(offsets) > 254:
            raise ValueError("invalid occurrence count")
        if any(
            not self.face.get_char_index(ord(c))
            or (c != " " and not unicodedata.name(c, "").startswith("ARABIC LETTER"))
            for c in text
        ):
            raise ValueError("unsupported codepoint")
        buf = hb.Buffer()
        buf.add_codepoints(list(map(ord, text)))
        buf.direction, buf.script, buf.language = "rtl", "arab", "ar"
        hb.shape(self.font, buf)
        infos = buf.glyph_infos
        starts = sorted({g.cluster for g in infos}) + [len(text)]
        ends = dict(itertools.pairwise(starts))
        if starts[0] != 0 or any(a.cluster < b.cluster for a, b in itertools.pairwise(infos)):
            raise ValueError("unexpected cluster order")
        pen = 0
        items = []
        covered = set()
        for g, p in zip(infos, buf.glyph_positions):
            if not g.codepoint:
                raise ValueError("missing glyph")
            a, b = g.cluster, ends[g.cluster]
            owners = [j + 1 for j, (l, r) in enumerate(offsets) if l < b and a < r]
            left, top, pix = self.raster(g.codepoint)
            x = round((pen + p.x_offset) / 64) + left
            y = -round(p.y_offset / 64) - top
            pen += p.x_advance
            if not pix.any():
                continue
            if np.array_equal(pix, self.missing) or not owners:
                raise ValueError("missing or unassigned glyph")
            covered.update(owners)
            items.append((x, y, pix, owners[0] if len(owners) == 1 else 255, g.codepoint, a, b))
        if not items or covered != set(range(1, len(offsets) + 1)):
            raise ValueError("empty line or uncovered token")
        x0, y0 = min(g[0] for g in items), min(g[1] for g in items)
        width = max(x + p.shape[1] for x, y, p, *_ in items) - x0
        height = max(y + p.shape[0] for x, y, p, *_ in items) - y0
        # Fit the same 1024 x 128 frame as real data. Limit distortion on short lines.
        w, h = (
            min(W - 16, round(width * (H - 12) / height * 1.25)),
            min(H - 12, round(height * (W - 16) / width * 1.8)),
        )
        if w < 16 or h < 28:
            raise ValueError("unreadable scale")
        dx, dy = (W - w) // 2, (H - h) // 2
        ink = np.zeros((H, W), np.uint8)
        owner = np.zeros_like(ink)
        glyphs = []
        # Rasterize each positioned glyph into the same output frame. Only
        # overlapping ink from DIFFERENT tokens is ignored, not whole boxes.
        for x, y, pix, k, gid, a, b in items:
            l = dx + round((x - x0) * w / width)
            r = dx + round((x - x0 + pix.shape[1]) * w / width)
            t = dy + round((y - y0) * h / height)
            u = dy + round((y - y0 + pix.shape[0]) * h / height)
            if l >= r or t >= u:
                raise ValueError("glyph vanished")
            v = np.asarray(Image.fromarray(pix).resize((r - l, u - t), Image.Resampling.BOX))
            v = np.where(v < 4, 0, v).astype(np.uint8)
            if not v.any():
                raise ValueError("empty glyph")
            region = owner[t:u, l:r]
            overlap = (region != 0) & (region != k) & (v > 0)
            region[v > 0] = k
            region[overlap] = 255
            patch = ink[t:u, l:r]
            np.maximum(patch, v, out=patch)
            glyphs.append([gid, a, b, k, l, t, r, u])
        if not ((owner > 0) & (owner < 255)).any():
            raise ValueError("no labeled ink")
        return 255 - ink, owner, glyphs
