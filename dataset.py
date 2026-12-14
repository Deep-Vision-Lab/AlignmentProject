"""One image/text dataset for synthetic pairs, Arabic manifests and Bridge V3.

Native line crops reproduce the dataset builder's XML envelope and safety margin.
Default preprocessing has no foreground crop, geometric augmentation, or padding.
The opt-in content crop trims blank scan margins before resizing.
Bridge items always retain the real/positive relationship (including its mask).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
from collections import Counter
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset
from text_embedding import ARABIC_LETTERS, clean_letters, read_side_text, restore_transcript_spaces
from parameters import negatives_enabled


def generate_negative_transcripts(text, *, count=3, operations='substitute,adjacent,blocks,words,shift,shuffle',
                                  severity=.35, seed=42, sample_id='', epoch=0, vocabulary=None,
                                  equivalents=(), curriculum_epochs=0, return_metadata=False):
    """Bounded sequence corruption; stable seed independent of workers/Python hash.

    Compare after the loss's NFKC/Arabic filtering. Collapse equal-letter runs
    for a conservative topology-equivalence rejection (DTW can stretch runs).
    Early epochs use larger edits and prefer substitution; later epochs use the
    configured mixture/severity. Validation uses epoch=0, no curriculum.
    """
    letters = clean_letters(text)
    original = ''.join(letters)
    ops = operations.split(',') if isinstance(operations, str) else list(operations)
    if count < 1 or not 0 < severity <= 1 or not ops or not set(ops) <= {'substitute','adjacent','blocks','words','shift','shuffle'}:
        raise ValueError('Invalid negative-generation settings')
    # With no fixed inventory, mirror the DTW positive loss: base alphabet plus
    # all normalized letters in this positive line. A configured inventory is
    # strict, and still rejects genuinely unsupported positives/candidates.
    vocab = list(dict.fromkeys(vocabulary if vocabulary is not None else ARABIC_LETTERS + original))
    if any(clean_letters(c) != [c] for c in vocab):
        raise ValueError('Negative vocabulary must contain normalized supported Arabic letters')
    def signature(value):
        return ''.join(c for i, c in enumerate(value) if i == 0 or c != value[i-1])
    forbidden = {signature(''.join(clean_letters(v))) for v in (text, *equivalents)}
    stats = dict(requested=count, generated=0, shortfall=count, attempts=0, rejections={}, operations={})
    if not letters or not set(letters) <= set(vocab):
        stats['rejections']['empty_positive' if not letters else 'unsupported_positive'] = count
        return ([], stats, []) if return_metadata else ([], stats)
    digest = hashlib.sha256(f'{seed}\0{sample_id}\0{epoch}'.encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], 'big'))
    progress = min(1., max(0, epoch-1) / max(1, curriculum_epochs)) if curriculum_epochs else 1.
    strength = severity + (min(1., severity * 2) - severity) * (1-progress)
    stats['severity'] = strength
    negatives, metadata = [], []
    for _ in range(max(12, 24 * count)):
        if len(negatives) == count:
            break
        stats['attempts'] += 1
        op = 'substitute' if 'substitute' in ops and rng.random() > progress else rng.choice(ops)
        candidate = letters.copy()
        changed_positions = None
        edits = max(1, round(len(letters) * strength))
        if op == 'substitute':
            changed_positions = sorted(rng.sample(range(len(candidate)), min(edits, len(candidate))))
            for i in changed_positions:
                choices = [c for c in vocab if c != candidate[i]]
                if choices: candidate[i] = rng.choice(choices)
        elif op == 'adjacent':
            for _ in range(edits):
                choices = [i for i in range(len(candidate)-1) if candidate[i] != candidate[i+1]]
                if choices:
                    i = rng.choice(choices)
                    candidate[i], candidate[i+1] = candidate[i+1], candidate[i]
        elif op == 'words':
            words = [''.join(clean_letters(w)) for w in str(text).split()]
            words = [w for w in words if w]
            if len(words) >= 2:
                a, b = rng.sample(range(len(words)), 2)
                words[a], words[b] = words[b], words[a]
                candidate = list(''.join(words))
        elif len(candidate) >= 2:
            size = min(len(candidate), 8, max(2, edits))
            start = rng.randrange(len(candidate)-size+1)
            segment = candidate[start:start+size]
            if op == 'shuffle': rng.shuffle(segment)
            elif op == 'shift':
                offset = rng.randrange(1, len(segment))
                segment = segment[offset:] + segment[:offset]
            else:  # reorder two short adjacent blocks
                cut = rng.randrange(1, len(segment))
                segment = segment[cut:] + segment[:cut]
            candidate[start:start+size] = segment
        value = ''.join(candidate)
        normalized = ''.join(clean_letters(value))
        reason = ('empty_or_unsupported' if not value or value != normalized or not set(value) <= set(vocab)
                  else 'identical' if value == original else 'duplicate' if value in negatives
                  else 'equivalent_or_duration_only' if signature(value) in forbidden else None)
        if reason:
            stats['rejections'][reason] = stats['rejections'].get(reason, 0) + 1
        else:
            negatives.append(value)
            metadata.append(dict(text=value, operation=op,
                                 corruption_ratio=sum(a != b for a, b in zip(original, value)) / len(original),
                                 changed_positions=changed_positions))
            stats['operations'][op] = stats['operations'].get(op, 0) + 1
    stats['generated'] = len(negatives)
    stats['shortfall'] = count - len(negatives)
    return (negatives, stats, metadata) if return_metadata else (negatives, stats)


def generate_typed_negative_transcripts(text, *, strong_count=2, local_count=1, order_count=1,
                                        strong_severity=.75, local_severity=.30, seed=42,
                                        sample_id='', epoch=0, vocabulary=None, equivalents=()):
    """Identity-changing globals, position-labelled local edits, and identity-preserving order edits.

    Short/repetitive lines can be infeasible; bounded retries report shortfalls
    rather than fabricating a negative. The deterministic seed includes identity
    and epoch, never Python's process-randomized hash or worker state.
    """
    original = ''.join(clean_letters(text))
    requested = {'strong_global': strong_count, 'local_substitution': local_count,
                 'order_negative': order_count}
    if any(n < 0 for n in requested.values()):
        raise ValueError('Typed negative counts must be nonnegative')
    vocab = list(dict.fromkeys(vocabulary if vocabulary is not None else ARABIC_LETTERS + original))
    if any(clean_letters(char) != [char] for char in vocab):
        raise ValueError('Negative vocabulary must contain normalized Arabic letters only')
    def signature(value):
        return ''.join(char for index, char in enumerate(value) if index == 0 or char != value[index-1])
    forbidden = {signature(''.join(clean_letters(value))) for value in (text, *equivalents)}
    stats = dict(requested=sum(requested.values()), generated=0, shortfall=0, attempts=0,
                 rejections={}, operations={}, by_type={name: dict(requested=n, generated=0, shortfall=n)
                                                     for name, n in requested.items()})
    if not original or not set(original) <= set(vocab):
        reason = 'empty_positive' if not original else 'unsupported_positive'
        stats['rejections'][reason] = stats['requested']
        stats['shortfall'] = stats['requested']
        return [], stats, []
    rng = random.Random(int.from_bytes(hashlib.sha256(
        f'{seed}\0{sample_id}\0{epoch}\0hybrid_typed'.encode()).digest()[:8], 'big'))
    seen = {original}
    negatives, metadata = [], []
    def accept(candidate, kind, operation, changed=None, order_change=0.):
        value = ''.join(candidate)
        if not value or value != ''.join(clean_letters(value)) or not set(value) <= set(vocab):
            reason = 'empty_or_unsupported'
        elif value in seen:
            reason = 'duplicate_or_identical'
        elif signature(value) in forbidden:
            reason = 'equivalent_or_duration_only'
        elif kind == 'strong_global' and Counter(value) == Counter(original):
            reason = 'strong_preserved_identity_inventory'
        elif kind == 'order_negative' and Counter(value) != Counter(original):
            reason = 'order_changed_identity'
        else:
            reason = None
        if reason:
            stats['rejections'][reason] = stats['rejections'].get(reason, 0) + 1
            return False
        seen.add(value)
        changed = sorted(changed or [])
        detail = dict(text=value, negative_type=kind, operation=operation,
                      corruption_ratio=len(changed) / len(original),
                      changed_positions=changed if kind == 'local_substitution' else None,
                      original_letters=[original[i] for i in changed] if kind == 'local_substitution' else None,
                      replacement_letters=[value[i] for i in changed] if kind == 'local_substitution' else None,
                      order_change_ratio=order_change if kind == 'order_negative' else None)
        negatives.append(value); metadata.append(detail)
        stats['operations'][operation] = stats['operations'].get(operation, 0) + 1
        stats['by_type'][kind]['generated'] += 1
        return True

    length = len(original)
    strong_edits = min(length, max(math.ceil(.70 * length), round(strong_severity * length)))
    for _ in range(max(12, strong_count * 32)):
        if stats['by_type']['strong_global']['generated'] == strong_count:
            break
        stats['attempts'] += 1
        operation = rng.choice(('strong_substitute', 'mixed_substitute', 'multi_block_substitute'))
        if operation == 'strong_substitute':
            positions = rng.sample(range(length), strong_edits)
        elif operation == 'mixed_substitute':
            span = min(length, max(1, strong_edits // 2))
            start = rng.randrange(length - span + 1)
            positions = list(range(start, start + span))
            positions += rng.sample([i for i in range(length) if i not in positions], strong_edits - span)
        else:
            positions = set()
            for _block in range(2 * length):
                if len(positions) >= strong_edits:
                    break
                start = rng.randrange(length)
                positions.update(range(start, min(length, start + max(1, strong_edits // 3))))
            positions = list(positions)[:strong_edits]
            if len(positions) < strong_edits:
                positions += rng.sample([i for i in range(length) if i not in positions],
                                        strong_edits - len(positions))
        candidate = list(original)
        fresh = [char for char in vocab if char not in original]
        for pos in positions:
            choices = fresh or [char for char in vocab if char != candidate[pos]]
            if choices:
                candidate[pos] = rng.choice(choices)
        changed = [pos for pos in positions if candidate[pos] != original[pos]]
        if len(changed) >= math.ceil(.70 * length):
            accept(candidate, 'strong_global', operation, changed)

    local_edits = min(length, max(1, round(local_severity * length)))
    for _ in range(max(12, local_count * 32)):
        if stats['by_type']['local_substitution']['generated'] == local_count:
            break
        stats['attempts'] += 1
        positions = sorted(rng.sample(range(length), local_edits))
        candidate = list(original)
        for pos in positions:
            choices = [char for char in vocab if char != original[pos]]
            if choices:
                candidate[pos] = rng.choice(choices)
        changed = [pos for pos in positions if candidate[pos] != original[pos]]
        if changed:
            accept(candidate, 'local_substitution', 'local_substitute', changed)

    order_ops = ('adjacent', 'blocks', 'words', 'shift', 'shuffle')
    for attempt in range(max(12, order_count * 32)):
        if stats['by_type']['order_negative']['generated'] == order_count:
            break
        stats['attempts'] += 1
        operation = rng.choice(order_ops)
        candidates, _ = generate_negative_transcripts(
            text, count=1, operations=operation, severity=.35, seed=seed,
            sample_id=f'{sample_id}:typed-order:{attempt}', epoch=epoch,
            vocabulary=vocab, equivalents=equivalents)
        if candidates:
            candidate = candidates[0]
            movement = sum(a != b for a, b in zip(original, candidate)) / length
            accept(list(candidate), 'order_negative', operation, order_change=movement)
    for kind, row in stats['by_type'].items():
        row['shortfall'] = row['requested'] - row['generated']
    stats['generated'] = len(negatives)
    stats['shortfall'] = stats['requested'] - stats['generated']
    return negatives, stats, metadata


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=512)
def _xml_lines(side_dir):
    side = Path(side_dir)
    boxes = []
    for elem in ET.parse(side / 'original.xml').getroot().findall('.//DocumentElement'):
        values = [elem.findtext(k) for k in ('X', 'Y', 'Width', 'Height')]
        if None not in values:
            x, y, w, h = [int(float(v)) for v in values]
            boxes.append((x, y, x + w, y + h, h, y + h / 2))
    if not boxes:
        raise ValueError(f'No XML boxes in {side}')
    heights = sorted(b[4] for b in boxes if b[4] > 0)
    centers = sorted(b[5] for b in boxes)
    gaps = sorted(b - a for a, b in zip(centers, centers[1:]) if b > a)
    median_h = heights[len(heights) // 2] if heights else 40
    median_gap = gaps[len(gaps) // 2] if gaps else median_h
    threshold = max(int(max(.6 * median_h, .6 * median_gap)), 25)
    lines = []
    for box in sorted(boxes, key=lambda b: b[5]):
        if lines and abs(box[5] - lines[-1][-1][5]) < threshold:
            lines[-1].append(box)
        else:
            lines.append([box])
    lines.sort(key=lambda line: min(b[1] for b in line))
    originals = sorted(side.glob('original_image.*'))
    if not originals:
        raise FileNotFoundError(f'XML mapping requires original_image.* in {side}')
    with Image.open(originals[0]) as image:
        page_size = image.size
    return lines, page_size


def xml_crop_bounds(image_path, image_size, margin_ratio=.05, minimum_margin=2):
    """Four-sided crop in *saved line* pixels, including builder's 25% y padding."""
    path = Path(image_path)
    match = re.fullmatch(r'line_(\d+)', path.stem)
    if path.parent.name != 'linesImages' or not match:
        raise ValueError(f'Not a native linesImages/line_N image: {path}')
    lines, (page_w, page_h) = _xml_lines(str(path.parent.parent))
    index = int(match[1]) - 1
    if not 0 <= index < len(lines):
        raise ValueError(f'Line {index + 1} outside XML with {len(lines)} lines: {path}')
    line = lines[index]
    x0, y0 = min(b[0] for b in line), min(b[1] for b in line)
    x1, y1 = max(b[2] for b in line), max(b[3] for b in line)
    pad = int(.25 * max(1, y1 - y0))
    saved_y0, saved_y1 = max(0, y0 - pad), min(page_h, y1 + pad)
    w, h = image_size
    sx, sy = w / page_w, h / max(1, saved_y1 - saved_y0)
    margin = max(minimum_margin, round(max(1., (y1 - y0) * sy) * margin_ratio))
    bounds = (max(0, round(x0 * sx) - margin),
              max(0, round((y0 - saved_y0) * sy) - margin),
              min(w, round(x1 * sx) + margin),
              min(h, round((y1 - saved_y0) * sy) + margin))
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError(f'Invalid XML crop {bounds}: {path}')
    return bounds


def scan_augment(image):
    """Current scan-only defaults; intensity changes never move image geometry."""
    if random.random() >= .95:
        return image
    image = ImageEnhance.Brightness(image).enhance(random.uniform(.88, 1.12))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(.78, 1.22))
    if random.random() < .55:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(.35, 1.4)))
    values = np.array(image, dtype=np.float32)
    if random.random() < .75:
        noise = np.random.normal(0, random.uniform(5., 16.), values.shape[:2])
        values += noise if values.ndim == 2 else noise[..., None]
    if random.random() < .30:
        count = round(values.shape[0] * values.shape[1] * .001)
        ys = np.random.randint(values.shape[0], size=count)
        xs = np.random.randint(values.shape[1], size=count)
        dust = np.random.choice([0, 255], size=count)
        values[ys, xs] = dust if values.ndim == 2 else dust[:, None]
    return Image.fromarray(values.clip(0, 255).astype(np.uint8))


def content_crop_bounds(image):
    """Find writing bounds in source pixels, excluding outer page-frame strips.

    This operates on image pixels alone, independently of XML, text, and masks.
    Uniform images retain their extent. Small components are retained at low
    resolutions so dots and diacritics are not treated as margin noise.
    """
    from scipy.ndimage import label, find_objects, sobel, maximum_filter1d

    gray = np.asarray(image.convert('L'))
    height, width = gray.shape
    if int(gray.max()) - int(gray.min()) < 20:
        return (0, 0, width, height)
    histogram = np.bincount(gray.ravel(), minlength=256).astype(float)
    counts = histogram.cumsum()
    sums = (histogram * np.arange(256)).cumsum()
    denominator = counts * (counts[-1] - counts)
    variance = np.divide((sums[-1] * counts - sums * counts[-1]) ** 2,
                         denominator, out=np.zeros(256), where=denominator > 0)
    threshold = max(int(variance.argmax()), float(np.quantile(gray, .9)) - 90)
    ink = gray <= threshold
    # A page rule crosses almost the entire line height. Clear the strip from
    # that rule to the image edge, including any decorative border outside it.
    edge_width = max(2, round(width * .12))
    vertical = np.flatnonzero(ink.sum(axis=0) >= .95 * height)
    left = list(vertical[vertical < edge_width])
    right = list(vertical[vertical >= width - edge_width])
    # Scan borders can be slanted or lighter than ink. Detect their long edge
    # segments as well, rather than requiring one dark column at every row.
    edges = maximum_filter1d(np.abs(sobel(gray.astype(float), axis=1)) >= 30,
                             size=3, axis=1)
    columns = np.unique(np.concatenate((np.arange(min(edge_width, width)),
                                       np.arange(max(0, width-edge_width), width))))
    rows = np.arange(height)
    for slope in np.linspace(-.15, .15, 31):
        offsets = np.rint((rows-(height-1)/2) * slope).astype(int)
        xs = columns[None, :] + offsets[:, None]
        valid = (xs >= 0) & (xs < width)
        votes = (edges[rows[:, None], np.clip(xs, 0, width-1)] & valid).sum(axis=0)
        for column in columns[votes >= .9 * height]:
            low, high = int(column+offsets.min()), int(column+offsets.max())
            if high < edge_width: left.append(high + 1)
            if low >= width-edge_width: right.append(low - 1)
    if left: ink[:, :min(width, int(max(left)) + 1)] = False
    if right: ink[:, max(0, int(min(right))):] = False
    edge_height = max(1, round(height * .08))
    horizontal = np.flatnonzero(ink.sum(axis=1) >= .95 * width)
    top = horizontal[horizontal < edge_height]
    bottom = horizontal[horizontal >= height - edge_height]
    if len(top): ink[:int(top[-1]) + 1] = False
    if len(bottom): ink[int(bottom[0]):] = False
    components, _ = label(ink)
    sizes = np.bincount(components.ravel())
    minimum_area = max(1, round(height * height * .00015))
    boxes = [slices for component, slices in enumerate(find_objects(components), 1)
             if slices is not None and sizes[component] >= minimum_area]
    if not boxes:
        return (0, 0, width, height)
    return (min(s[1].start for s in boxes), min(s[0].start for s in boxes),
            max(s[1].stop for s in boxes), max(s[0].stop for s in boxes))


def prepare_image(path, image_size=(128, 1024), grayscale=True, crop='auto',
                  bbox=None, augment=False, binarize=False, *, preserve_aspect_ratio=False,
                  window_width=None, window_stride=None, foreground_threshold=.05,
                  original_image_size=False):
    """Return prepared PIL, normalized tensor and invertible direct-resize geometry.

    auto: strict XML for native lines, explicit bbox if supplied, otherwise full
    source. xml requires native XML; none is an explicit full-source override.
    content trims blank margins from the actual image (or explicit bbox) before
    resizing, without reading annotation folders or adding artificial padding.
    """
    if crop not in {'auto', 'xml', 'none', 'content'}:
        raise ValueError('crop must be auto, xml, none or content')
    path = Path(path)
    with Image.open(path) as source:
        source_size = source.size
        bounds = (0, 0, *source_size)
        if crop != 'none':
            if bbox is not None:
                bounds = tuple(map(int, bbox))
            elif crop == 'xml' or (crop == 'auto' and path.parent.name == 'linesImages'):
                bounds = xml_crop_bounds(path, source_size)
        x0, y0, x1, y1 = bounds
        if not (0 <= x0 < x1 <= source.width and 0 <= y0 < y1 <= source.height):
            raise ValueError(f'Crop {bounds} outside source {source_size}: {path}')
        if crop == 'content':
            left, top, right, bottom = content_crop_bounds(source.crop(bounds))
            bounds = (x0 + left, y0 + top, x0 + right, y0 + bottom)
            x0, y0, x1, y1 = bounds
        image = source.crop(bounds).convert('L' if grayscale else 'RGB')
    if augment:
        image = scan_augment(image)
    if original_image_size and not preserve_aspect_ratio:
        raise ValueError('original_image_size requires variable-width preprocessing')
    if original_image_size:
        w, h = image.size
    else:
        h, w = map(int, image_size)
        if preserve_aspect_ratio:
            w = max(1, round((x1 - x0) * h / (y1 - y0)))
        image = image.resize((w, h), Image.Resampling.BILINEAR)
    if binarize:
        image = image.point(lambda p: 255 if p >= 180 else 0)
    real_width = w
    confidence = None
    if window_width is not None:
        from window_geometry import window_starts
        if window_stride is None:
            raise ValueError('window_stride is required with window_width')
        gray = np.asarray(image.convert('L'), dtype=np.float32) / 255.
        # Estimate paper tone from both border and dominant image tone. The
        # absolute deviation handles dark-on-light and light-on-dark sources.
        border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
        paper = float(np.median(border))
        if abs(paper - .5) < .08:
            paper = float(np.median(gray))
        foreground = np.abs(gray - paper) > .18
        if w < window_width:
            from PIL import ImageOps
            fill = int(round(paper * 255))
            image = ImageOps.expand(image, border=(0, 0, window_width - w, 0), fill=fill)
            w = window_width
        starts = window_starts(w, window_width, window_stride, shift_last=preserve_aspect_ratio)
        confidence = []
        ink_pixels = []
        for start in starts:
            end = min(start + window_width, real_width)
            ratio = float(foreground[:, start:end].mean()) if end > start else 0.
            confidence.append(max(0., 1. - ratio / foreground_threshold) ** 2)
            ink_pixels.append(int(foreground[:, start:end].sum()))
    else:
        starts = None
        ink_pixels = None
    pixels = np.array(image, dtype=np.float32) / 255.
    pixels = pixels[..., None] if pixels.ndim == 2 else pixels
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
    mean, std = ((.449,), (.226,)) if grayscale else ((.485, .456, .406), (.229, .224, .225))
    tensor = (tensor - tensor.new_tensor(mean)[:, None, None]) / tensor.new_tensor(std)[:, None, None]
    geometry = dict(source_size=list(source_size), crop=list(bounds), model_size=[w, h],
                    scale_x=real_width / (x1 - x0), scale_y=h / (y1 - y0),
                    padding=w > real_width, real_width=real_width,
                    artificial_pixel_columns=w-real_width, window_starts=starts,
                    valid_windows=len(starts) if starts is not None else None,
                    space_confidence=confidence, font_ink_pixels=ink_pixels)
    return image, tensor, geometry


class AlignmentDataset(Dataset):
    def __init__(self, root, dataset_type='auto', split=None, augment=False, paired=False,
                 image_size=(128, 1024), grayscale=True, crop='auto', binarize=False,
                 books=None, preserve_aspect_ratio=False, window_width=None,
                 window_stride=None, space_foreground_threshold=.05,
                 original_image_size=False):
        roots = tuple(root) if isinstance(root, (tuple, list)) else (root,)
        if not roots or len({str(Path(path).expanduser().resolve()) for path in roots}) != len(roots):
            raise ValueError('Dataset roots must be distinct and nonempty')
        self.root = Path(roots[0]).expanduser().resolve()
        self.source_roots = tuple(str(Path(path).expanduser().resolve()) for path in roots)
        self.augment = bool(augment and split not in {'val', 'valid', 'test'})
        self.paired = bool(paired)
        self.negative_config = None
        self.negative_epoch = 0
        self.evaluation_view = False
        self.image_size, self.grayscale, self.crop, self.binarize = image_size, grayscale, crop, binarize
        self.preserve_aspect_ratio = preserve_aspect_ratio
        self.original_image_size = original_image_size
        self.window_width, self.window_stride = window_width, window_stride
        self.space_foreground_threshold = space_foreground_threshold
        if self.preserve_aspect_ratio and (not self.window_width or not self.window_stride):
            raise ValueError('Variable-width dataset requires window_width and window_stride')
        if len(roots) > 1:
            if books is not None or paired or dataset_type not in {'auto', 'real'}:
                raise ValueError('Combined line datasets require auto-discovered books, unpaired real data')
            if len({Path(path).name for path in self.source_roots}) != len(self.source_roots):
                raise ValueError('Combined dataset roots need distinct folder names for stable IDs')
            self.dataset_type, self.source_layout = 'real', 'multi_book'
            self.records, selected = [], []
            for source in self.source_roots:
                folder = Path(source)
                local_books = tuple(sorted(p.name[4:] for p in folder.iterdir()
                                           if p.is_dir() and p.name in {'BookA', 'BookB', 'BookC'}
                                           and (p / 'lines.jsonl').is_file()))
                child = AlignmentDataset(source, dataset_type='real', augment=False,
                    image_size=image_size, grayscale=grayscale, crop=crop, binarize=binarize,
                    books=local_books or None, preserve_aspect_ratio=preserve_aspect_ratio,
                    window_width=window_width, window_stride=window_stride,
                    space_foreground_threshold=space_foreground_threshold,
                    original_image_size=original_image_size)
                namespace = folder.name
                for record in child.records:
                    record['sample_id'] = f'{namespace}:{record["sample_id"]}'
                    record['group_id'] = f'{namespace}:{record["group_id"]}'
                    record['book_id'] = f'{namespace}:{record["book_id"]}'
                    for side in record['sides']:
                        side['domain_id'] = f'{namespace}:{side["domain_id"]}'
                    self.records.append(record)
                selected.extend(f'{namespace}:{book}' for book in child.selected_books)
            self.selected_books = tuple(selected)
            if len({r['sample_id'] for r in self.records}) != len(self.records):
                raise ValueError('Combined dataset contains duplicate sample IDs')
            if not self.records:
                raise ValueError('Combined dataset contains no line records')
            return
        manifest = self.root if self.root.is_file() else self.root / 'dataset_manifest.jsonl'
        if self.root.is_file():
            self.root = self.root.parent
        if not manifest.exists() and (self.root / 'anchor_index.jsonl').exists():
            manifest = self.root / 'anchor_index.jsonl'
        named_books = (() if manifest.exists() else tuple(sorted(
            p.name for p in self.root.iterdir() if p.is_dir()
            and re.fullmatch(r'P[0-9]+', p.name)
            and (p / 'images').is_dir() and (p / 'text').is_dir())))
        if not manifest.exists() and not named_books:
            # Recent ArabicData2 exports use "Book A"/"Book B" directories;
            # the manuscript identity is the common filename prefix.
            book_folders = [p for p in self.root.iterdir() if p.is_dir()
                            and re.fullmatch(r'Book [A-Z]', p.name)
                            and (p / 'images').is_dir() and (p / 'text').is_dir()]
            names = []
            for folder in book_folders:
                prefixes = {p.stem.split('_', 1)[0] for p in (folder / 'images').glob('*.png')}
                if len(prefixes) != 1 or not re.fullmatch(r'P[0-9]+', next(iter(prefixes))):
                    raise ValueError(f'{folder}: expected one P-number manuscript prefix')
                names.append(next(iter(prefixes)))
            named_books = tuple(sorted(names))
        selected_books = tuple(books) if books is not None else (named_books or ('A', 'B'))
        if not selected_books or len(set(selected_books)) != len(selected_books) or any(
                book not in {'A', 'B', 'C'} and not re.fullmatch(r'P[0-9]+', book)
                for book in selected_books):
            raise ValueError('books must be a nonempty selection of A, B, C or P-number folders')
        book_manifests = {book: self.root / f'Book{book}' / 'lines.jsonl' for book in selected_books}
        flat_indexes = {book: self.root / f'Book{book}' / 'align' / 'alignments.csv'
                        for book in selected_books}
        named_folders = {book: (self.root / book if (self.root / book).is_dir() else
                                next((p for p in self.root.iterdir() if p.is_dir()
                                      and re.fullmatch(r'Book [A-Z]', p.name)
                                      and any((p / 'images').glob(book + '_*.png'))), self.root / book))
                         for book in selected_books}
        self.source_layout = ('book_lines' if all(path.is_file() for path in book_manifests.values())
                              else 'book_flat' if all(path.is_file() for path in flat_indexes.values())
                              else 'book_named' if all((path / 'images').is_dir() and
                                                       (path / 'text').is_dir()
                                                       for path in named_folders.values())
                              else None)
        if books is not None and self.source_layout is None:
            raise FileNotFoundError('Selected books need lines.jsonl, align/alignments.csv, '
                                    'or matching images/ and text/ folders: ' +
                                    ', '.join(selected_books))
        self.selected_books = selected_books if self.source_layout else None
        rows = []
        if manifest.exists():
            rows = [json.loads(s) for s in manifest.read_text(encoding='utf-8').splitlines() if s.strip()]
        if dataset_type == 'auto':
            dataset_type = ('real_synthetic' if rows and ('anchor_id' in rows[0] or rows[0].get('bridge'))
                            else 'real' if rows or self.source_layout else 'synthetic')
        if dataset_type not in {'synthetic', 'real', 'real_synthetic'}:
            raise ValueError(f'Unknown dataset_type {dataset_type}')
        self.dataset_type = dataset_type
        if self.source_layout and dataset_type != 'real':
            raise ValueError('Book line datasets require dataset_type=real')
        if self.source_layout and paired:
            raise ValueError('ArabicData contains independent book lines, not paired line records')
        self.records = []
        page_hashes = {}

        def resolve(value):
            p = Path(value).expanduser()
            p = p if p.is_absolute() else self.root / p
            # Manifests may have been produced on another machine and store
            # absolute paths from that checkout. Rebase paths rooted at this
            # dataset directory onto the dataset currently being loaded.
            if not p.is_file() and Path(value).expanduser().is_absolute():
                parts = p.parts
                anchors = [i for i, part in enumerate(parts) if part == self.root.name]
                if anchors:
                    rebased = self.root.joinpath(*parts[anchors[-1] + 1:])
                    if rebased.is_file():
                        p = rebased
            if not p.is_file():
                raise FileNotFoundError(p)
            return str(p.resolve())

        def side_record(side, group):
            image = resolve(side.get('line_image_path') or side['image'])
            p = Path(image)
            if p.parent.name == 'linesImages':
                # Native own-side association is authoritative, on BOTH sides.
                text = resolve(p.parent.parent / 'text/final/original' / (p.stem + '.txt'))
                originals = sorted(p.parent.parent.glob('original_image.*'))
                if originals:
                    key = str(originals[0])
                    if key not in page_hashes:
                        page_hashes[key] = file_hash(key)
                    group = 'page:' + page_hashes[key]
            else:
                text = resolve(side.get('text_original_path') or side['text'])
                group = str(side.get('group_id') or side.get('page_id') or side.get('page_dir') or group)
            mask = side.get('alignment_mask_path') or side.get('mask')
            domain = side.get('font_id') or side.get('manuscript_id') or side.get('writer_id')
            if domain is None and p.parent.name == 'linesImages':
                domain = p.parents[2].name  # manuscript enclosing the page directory
            return dict(image=image, text=text, mask=resolve(mask) if mask else None,
                        equivalent_transcripts=side.get('equivalent_transcripts', []),
                        group_id=group, bbox=side.get('bbox'),
                        domain_id=str(domain) if domain is not None else None)

        if self.source_layout == 'book_lines':
            # ArabicData exports already-cropped physical lines. BoundingBoxes
            # contain subword annotations (some unverified), not a safe line crop.
            # Keep each whole exported image and the exact matching text file.
            for book, book_manifest in book_manifests.items():
                for row in (json.loads(s) for s in book_manifest.read_text(encoding='utf-8').splitlines() if s.strip()):
                    if row.get('side') != book:
                        raise ValueError(f'{book_manifest}: expected side {book}, got {row.get("side")}')
                    line_id = str(row['line_id'])
                    page = f'book:{book}:{row["writer_id"]}:{row["page_id"]}'
                    try:
                        text_path = resolve(row['text_path'])
                    except FileNotFoundError:
                        if not row.get('raw_text'):
                            raise
                        text_path = None
                    side = dict(image=resolve(row['image_path']), text=text_path,
                                raw_text=row.get('raw_text'), mask=None,
                                equivalent_transcripts=[], group_id=page, bbox=None,
                                domain_id=f'{book}:{row["writer_id"]}')
                    self.records.append(dict(sides=[side], sample_id=f'Book{book}:{line_id}',
                                             label=None, split=None, anchor_id='', book_id=book,
                                             source_pairs=[str(o['pair_id']) for o in row.get('source_occurrences', [])
                                                           if o.get('pair_id') is not None]))
        elif self.source_layout == 'book_named':
            # The current ArabicData2 export uses the filename prefix before
            # _line_ as a page identity. Keep all lines of a page in one split.
            for book, folder in named_folders.items():
                images = {path.stem: path for path in (folder / 'images').glob('*.png')}
                texts = {path.stem: path for path in (folder / 'text').glob('*.txt')}
                if not images or images.keys() != texts.keys():
                    raise ValueError(f'{folder}: every PNG needs a same-stem TXT')
                for stem in sorted(images):
                    page, separator, line = stem.rpartition('_line_')
                    if not separator or not page.startswith(book + '_') or not line.isdigit():
                        raise ValueError(f'{images[stem]}: expected {book}_<page>_line_<number>')
                    side = dict(image=str(images[stem].resolve()), text=str(texts[stem].resolve()),
                                raw_text=None, mask=None, equivalent_transcripts=[],
                                group_id=f'book:{book}:{page}', bbox=None, domain_id=book)
                    self.records.append(dict(sides=[side], sample_id=f'{book}:{stem}',
                                             label=None, split=None, anchor_id='', book_id=book,
                                             source_pairs=[]))
        elif self.source_layout == 'book_flat':
            # ArabicData2 has one full line image and transcript per numeric ID.
            # Its CSV's original line-level splits cross pages, so use the page
            # metadata only for our group-safe train/validation/test split.
            for book, index_path in flat_indexes.items():
                folder = self.root / f'Book{book}'
                images = {path.stem: path for path in folder.glob('*.png')}
                texts = {path.stem: path for path in folder.glob('*.txt')}
                if not images or images.keys() != texts.keys():
                    raise ValueError(f'{folder}: every line PNG needs a same-stem TXT')
                pages = {}
                with index_path.open(encoding='utf-8-sig', newline='') as stream:
                    for row in csv.DictReader(stream):
                        line = row['line'].strip()
                        identity = (row['manuscript'].strip(), row['page'].strip())
                        if not all(identity) or (line in pages and pages[line] != identity):
                            raise ValueError(f'{index_path}: missing/conflicting page for line {line}')
                        pages[line] = identity
                if images.keys() != pages.keys():
                    raise ValueError(f'{index_path}: CSV lines disagree with image/text pairs')
                for line in sorted(images, key=lambda value: (0, int(value)) if value.isdigit() else (1, value)):
                    manuscript, page = pages[line]
                    side = dict(image=resolve(images[line].resolve()), text=resolve(texts[line].resolve()),
                                raw_text=None, mask=None, equivalent_transcripts=[],
                                group_id=f'book:{book}:{manuscript}:{page}', bbox=None,
                                domain_id=f'{book}:{manuscript}')
                    self.records.append(dict(sides=[side], sample_id=f'Book{book}:{line}',
                                             label=None, split=None, anchor_id='', book_id=book,
                                             source_pairs=[]))
        elif dataset_type == 'synthetic':
            for path in sorted((self.root / 'images').glob('img1_*.png')):
                idx = path.stem.split('_', 1)[1]
                sides = [side_record({'image': f'images/img{n}_{idx}.png',
                                      'text': f'texts/text{n}_{idx}.txt'}, idx) for n in (1, 2)]
                self._append(sides, f'synthetic:{idx}', None, None, paired)
        else:
            if not rows:
                raise FileNotFoundError(f'Missing/empty manifest: {manifest}')
            for number, row in enumerate(rows):
                anchor = str(row.get('anchor_id') or (row.get('bridge') or {}).get('anchor_id') or '')
                if dataset_type == 'real_synthetic' and row.get('label_type') == 'no_shared_content':
                    continue  # This view is explicitly real + POSITIVE synthetic.
                if dataset_type == 'real_synthetic' and not anchor:
                    raise ValueError('Bridge row missing anchor_id')
                group = anchor or str(row.get('pair_id', number))
                sides = [side_record(row.get('A') or row['real'], group),
                         side_record(row.get('B') or row['positive'], group)]
                if anchor:
                    for side in sides:
                        side['group_id'] = anchor
                self._append(sides, f'{group}:{number}', row.get('label_type'),
                             row.get('split'), paired or bool(anchor), anchor)
        # Deduplicate repeated manifest associations, not page/line-name aliases:
        # copies of one page can carry different annotations. Keep those records
        # together in one group without discarding either annotation.
        unique = {}
        for record in self.records:
            first = record['sides'][0]
            key = record['sample_id'] if len(record['sides']) == 2 else (first['image'], first['text'])
            if key in unique:
                previous = unique[key]
                previous_text = previous['sides'][0]
                old_value = (Path(previous_text['text']).read_bytes() if previous_text['text']
                             else previous_text['raw_text'].encode('utf-8'))
                new_value = Path(first['text']).read_bytes() if first['text'] else first['raw_text'].encode('utf-8')
                if (old_value != new_value
                        or previous['split'] != record['split']):
                    raise ValueError(f'Conflicting transcript/split for {key}')
                continue
            unique[key] = record
        self.records = list(unique.values())
        # A paired record links pages. Connected components prevent a page from
        # reaching multiple splits through different pairs.
        parent = {}
        def find(key):
            parent.setdefault(key, key)
            if parent[key] != key:
                parent[key] = find(parent[key])
            return parent[key]
        for record in self.records:
            groups = [s['group_id'] for s in record['sides']]
            for group in groups[1:]:
                parent[find(group)] = find(groups[0])
            # One exported page can occur in several source pairs. Linking all
            # occurrences keeps both books and repeated pages in one split.
            for pair_id in record.get('source_pairs', []):
                parent[find('bookpair:' + pair_id)] = find(groups[0])
        for record in self.records:
            record['group_id'] = find(record['sides'][0]['group_id'])
        if split is not None:
            wanted = 'val' if split == 'valid' else split
            self.records = [r for r in self.records if r['split'] == wanted]
            if not self.records:
                raise ValueError(f'No predefined {wanted} records; use create_dataloaders for generated splits')
        if not self.records:
            raise ValueError(f'No {dataset_type} records in {self.root}')

    def _append(self, sides, sample_id, label, split, paired, anchor=''):
        for index, selected in enumerate([sides] if paired else [[s] for s in sides]):
            identity = []
            for key in ('image', 'text'):
                path = Path(selected[0][key])
                identity.append(str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path))
            sid = sample_id if paired else hashlib.sha256('\0'.join(identity).encode()).hexdigest()
            self.records.append(dict(sides=selected, sample_id=sid, label=label,
                                     split='val' if split == 'valid' else split, anchor_id=anchor))

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        self.negative_epoch = 0 if self.evaluation_view else int(epoch)

    def __getitem__(self, index):
        record = self.records[index]
        images, texts, geometries, masks, window_tensors, window_masks = [], [], [], [], [], []
        for side in record['sides']:
            _, tensor, geometry = prepare_image(side['image'], self.image_size, self.grayscale,
                                                self.crop, side['bbox'], self.augment, self.binarize,
                                                preserve_aspect_ratio=self.preserve_aspect_ratio,
                                                window_width=self.window_width, window_stride=self.window_stride,
                                                foreground_threshold=self.space_foreground_threshold,
                                                original_image_size=self.original_image_size)
            images.append(tensor)
            if self.preserve_aspect_ratio:
                window_tensors.append(torch.stack([
                    tensor[..., start:start+self.window_width] for start in geometry['window_starts']]))
                window_masks.append(torch.ones(geometry['valid_windows'], dtype=torch.bool))
            else:
                window_tensors.append(None)
                window_masks.append(None)
            texts.append(read_side_text(side))
            geometries.append(geometry)
            mask = None
            if side['mask']:
                with Image.open(side['mask']) as source:
                    if list(source.size) != geometry['source_size']:
                        raise ValueError(f'Mask/source size mismatch: {side["mask"]}')
                    pixels = np.array(source.convert('L').crop(geometry['crop']).resize(
                        (geometry['real_width'], geometry['model_size'][1]), Image.Resampling.NEAREST))
                    if geometry['artificial_pixel_columns']:
                        pixels = np.pad(pixels, ((0,0),(0,geometry['artificial_pixel_columns'])))
                mask = torch.from_numpy((pixels >= 128).astype(np.float32))[None]
            masks.append(mask)
        result = dict(image=images[0], text=texts[0], image2=images[1] if len(images) == 2 else None,
                    text2=texts[1] if len(texts) == 2 else None, mask=masks[-1],
                    sample_id=record['sample_id'], group_id=record['group_id'], label=record['label'],
                    anchor_id=record['anchor_id'], book_id=record.get('book_id'), geometry=geometries,
                    domain_names=[side.get('domain_id') or record.get('book_id')
                                  for side in record['sides']],
                    image_paths=[s['image'] for s in record['sides']],
                    windows=window_tensors[0],
                    windows2=window_tensors[1] if len(window_tensors) == 2 else None,
                    window_valid_mask=window_masks[0],
                    window_valid_mask2=window_masks[1] if len(window_masks) == 2 else None,
                    padding_metadata=[dict(artificial_pixel_columns=g['artificial_pixel_columns'],
                                           sequence_padding=0) for g in geometries],
                    space_confidence=[g['space_confidence'] for g in geometries],
                    font_ink_pixels=[g['font_ink_pixels'] for g in geometries],
                    valid_window_counts=[g['valid_windows'] for g in geometries])
        c = self.negative_config
        if c is not None and negatives_enabled(c):
            negatives, diagnostics, metadata = [], [], []
            for i, (side, text) in enumerate(zip(record['sides'], texts)):
                if not self.evaluation_view and self.negative_epoch <= c.negative_warmup_epochs:
                    values, detail, entries = [], dict(requested=0, generated=0, shortfall=0, attempts=0,
                                                        rejections={'warmup': 1}, operations={}), []
                else:
                    if c.negative_loss_type == 'hybrid_typed':
                        values, detail, entries = generate_typed_negative_transcripts(
                            text, strong_count=c.strong_negative_count,
                            local_count=c.local_substitution_count, order_count=c.order_negative_count,
                            strong_severity=c.strong_negative_severity,
                            local_severity=c.local_substitution_severity, seed=c.negative_seed,
                            sample_id=f'{record["sample_id"]}:{i}', epoch=self.negative_epoch,
                            vocabulary=c.alphabet_inventory or None,
                            equivalents=side.get('equivalent_transcripts', []))
                    else:
                        values, detail, entries = generate_negative_transcripts(text, count=c.negative_count,
                            operations=c.negative_operations, severity=c.negative_severity, seed=c.negative_seed,
                            sample_id=f'{record["sample_id"]}:{i}', epoch=self.negative_epoch,
                            vocabulary=c.alphabet_inventory or None,
                            equivalents=side.get('equivalent_transcripts', []),
                            curriculum_epochs=0 if self.evaluation_view else c.negative_curriculum_epochs,
                            return_metadata=True)
                    if c.space_mode == 'optional':
                        values = [restore_transcript_spaces(text, value) for value in values]
                        for value, entry in zip(values, entries):
                            entry['text'] = value
                negatives.append(values); diagnostics.append(detail); metadata.append(entries)
            result.update(negative_texts=negatives, negative_stats=diagnostics,
                          negative_metadata=metadata)
        return result
