"""Shared, evaluation-only helpers for the single-checkpoint notebooks."""

from pathlib import Path

import torch
from torch.nn import functional as F

from dataset import prepare_image
from evaluation_utils import (available_representations, compute_pair_metrics, layer_representations,
                              load_pair_ground_truth, predict_cached_pair)


def evaluate_diagnostic_representation(session, pair, representation):
    """Score a Transformer layer with the checkpoint's trained character head.

    Disentangled models have 128D intermediate states but 96/128D letter
    embeddings. The projection is required for letter-evidence matching. Raw
    layer states remain available separately for cosine/attention diagnostics.
    No text or ground truth enters the prediction call.
    """
    if not (session.config.alignment_embedding == 'character'
            and representation in layer_representations(session)):
        return session.evaluate_pair(pair, representation)
    lines = []
    for side in pair['sides']:
        line = session.get_line_features(side, diagnostics=True)
        with torch.no_grad():
            projected = F.normalize(session.model.character_projection(
                line['raw_layer_features'][representation].to(session.device).float()), dim=-1)
        copy = dict(line)
        copy['features'] = dict(line['features'], **{representation: projected.cpu()})
        lines.append(copy)
    result = predict_cached_pair(session, pair, lines, representation)
    gt, provenance = load_pair_ground_truth(pair, lines)
    result['metrics'], result['ground_truth'] = compute_pair_metrics(
        result, session.config, preloaded_ground_truth=gt)
    result['metrics']['ground_truth_provenance'] = provenance
    result['diagnostic_projection'] = 'checkpoint character projection on raw Transformer layer output'
    return result


def same_line_crop_control(session, side, representation=None):
    """Match two overlapping real crops of one saved-split image, without GT.

    The result is a sanity control with *known crop provenance*, not a reviewed
    alignment annotation. Both masks retain original-image coordinates.
    """
    from PIL import Image

    config = session.config
    representation = representation or config.alignment_embedding
    with Image.open(side['image']) as image:
        width, height = image.size
    if width < 2 * config.window_width:
        raise ValueError('Source image too narrow for a two-crop control')
    boxes = [(0, 0, round(width * .70), height),
             (round(width * .30), 0, width, height)]
    lines = []
    for box in boxes:
        _, tensor, geometry = prepare_image(
            side['image'], (config.image_height, config.image_width),
            config.grayscale, config.crop, bbox=box, augment=False,
            binarize=config.binarize, preserve_aspect_ratio=config.preserve_aspect_ratio,
            original_image_size=config.original_image_size,
            window_width=config.window_width if config.variable_length_windows else None,
            window_stride=config.window_stride if config.variable_length_windows else None,
            foreground_threshold=config.space_foreground_threshold)
        with torch.no_grad():
            output = session.model(
                [tensor.to(session.device)] if config.variable_length_windows else tensor[None].to(session.device),
                space_confidence=[geometry['space_confidence']] if config.variable_length_windows else None)
        valid = output['token_valid'][0]
        features = {name: output[name][0][valid].detach().float().cpu()
                    for name in available_representations(config)}
        lines.append(dict(features=features, geometry=geometry,
                          physical=output['physical_window_indices'][0][valid].cpu().numpy(),
                          window_starts=output['window_starts'][0][valid].cpu().numpy(),
                          space_confidence=output['space_confidence'][0][valid].cpu().numpy()))
    pair = dict(sample_id='crop-control:' + str(Path(side['image']).resolve()),
                sides=[dict(side, bbox=box) for box in boxes], target=1,
                label='overlapping_crop_control',
                constructed_negative=False, annotations=[{}, {}],
                annotation_provenance='automatic overlapping crops; not reviewed GT')
    result = predict_cached_pair(session, pair, lines, representation)
    result['crop_boxes'] = boxes
    result['ground_truth'] = [None, None]
    result['metrics'], _ = compute_pair_metrics(result, config, preloaded_ground_truth=[None, None])
    result['metrics']['ground_truth_provenance'] = pair['annotation_provenance']
    return result


def character_font_probes(session, sides, pseudo, *, max_windows=600, seed=42):
    """Frozen-feature probes with line/page separation and DTW pseudo-labels.

    Returns per-representation and per-letter results plus a small plotting
    sample. These labels are diagnostic only and are never fed to the matcher.
    """
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupShuffleSplit

    rng = np.random.default_rng(seed)
    allowed = {row['side']['image']: row for row in session.allowed.values()}
    rows = {}
    for side in sides:
        image = side['image']
        if image not in pseudo or image not in allowed:
            continue
        labels, confidence, font = pseudo[image]
        line = session.get_line_features(side, diagnostics=True)
        if len(labels) != len(line['physical']):
            continue
        group = allowed[image]['group_id']
        names = list(dict.fromkeys((*layer_representations(session),
                                    *available_representations(session.config))))
        if 'font_projection' in line['features']:
            names += ['font_projection']
        for name in names:
            vectors = line['features'][name].numpy()
            bucket = rows.setdefault(name, [])
            for index, (letter, certainty) in enumerate(zip(labels, confidence)):
                if certainty > .5:
                    bucket.append((vectors[index], letter, font, group, image, index))
        # Non-adversarial input-pixel baseline: same valid windows, reduced to
        # 8x8 without learning. It is a probe only, never an alignment feature.
        config = session.config
        _, tensor, geometry = prepare_image(
            image, (config.image_height, config.image_width), config.grayscale,
            config.crop, bbox=side.get('bbox'), augment=False,
            binarize=config.binarize, preserve_aspect_ratio=config.preserve_aspect_ratio,
            original_image_size=config.original_image_size,
            window_width=config.window_width if config.variable_length_windows else None,
            window_stride=config.window_stride if config.variable_length_windows else None,
            foreground_threshold=config.space_foreground_threshold)
        bucket = rows.setdefault('input_pixels_8x8', [])
        for index, (letter, certainty) in enumerate(zip(labels, confidence)):
            if certainty <= .5:
                continue
            starts = geometry.get('window_starts')
            start = (int(starts[int(line['physical'][index])]) if starts is not None
                     else int(line['window_starts'][index]))
            patch = tensor[:, :, start:start + config.window_width][None].float()
            vector = F.interpolate(patch, size=(8, 8), mode='area').flatten().numpy()
            bucket.append((vector, letter, font, group, image, index))

    summary, by_letter, plotting = [], [], {}
    for name, records in rows.items():
        if not records:
            continue
        if len(records) > max_windows:
            chosen = rng.choice(len(records), max_windows, replace=False)
            records = [records[int(index)] for index in chosen]
        x = np.stack([r[0] for r in records])
        letters = np.asarray([r[1] for r in records])
        fonts = np.asarray([r[2] for r in records])
        groups = np.asarray([r[3] for r in records])
        plotting[name] = (x, letters, fonts, records)
        for task, targets in [('font', fonts), ('letter', letters)]:
            score = None
            if len(set(targets)) > 1 and len(set(groups)) > 2:
                train, test = next(GroupShuffleSplit(n_splits=1, test_size=.3,
                    random_state=seed).split(x, targets, groups))
                if len(set(targets[train])) > 1 and set(targets[test]).issubset(set(targets[train])):
                    model = LogisticRegression(max_iter=300).fit(x[train], targets[train])
                    score = float(balanced_accuracy_score(targets[test], model.predict(x[test])))
            summary.append(dict(representation=name, task=task, windows=len(x),
                                classes=len(set(targets)), held_out_balanced_accuracy=score,
                                label_provenance='DTW pseudo-label' if task == 'letter' else 'manuscript ID'))
        if len(set(fonts)) < 2:
            continue
        for letter in sorted(set(letters)):
            indices = np.flatnonzero(letters == letter)
            target = fonts[indices]
            if len(indices) < 8 or len(set(target)) < 2 or len(set(groups[indices])) < 3:
                continue
            per_font = [indices[target == font] for font in sorted(set(target))]
            keep = min(map(len, per_font))
            balanced = np.concatenate([rng.choice(v, keep, replace=False) for v in per_font])
            y = fonts[balanced]
            train, test = next(GroupShuffleSplit(n_splits=1, test_size=.3,
                random_state=seed).split(x[balanced], y, groups[balanced]))
            score = None
            if len(set(y[train])) == len(set(y[test])) == 2:
                model = LogisticRegression(max_iter=300).fit(x[balanced][train], y[train])
                score = float(balanced_accuracy_score(y[test], model.predict(x[balanced][test])))
            by_letter.append(dict(representation=name, letter=letter,
                                  balanced_windows=len(balanced), font_balanced_accuracy=score,
                                  label_provenance='DTW pseudo-label'))
    return pd.DataFrame(summary), pd.DataFrame(by_letter), plotting


def window_preview(session, side, logical_index):
    """Return the real input window for a diagnostic pseudo-label example."""
    config = session.config
    _, tensor, geometry = prepare_image(
        side['image'], (config.image_height, config.image_width),
        config.grayscale, config.crop, bbox=side.get('bbox'), augment=False,
        binarize=config.binarize, preserve_aspect_ratio=config.preserve_aspect_ratio,
        original_image_size=config.original_image_size,
        window_width=config.window_width if config.variable_length_windows else None,
        window_stride=config.window_stride if config.variable_length_windows else None,
        foreground_threshold=config.space_foreground_threshold)
    line = session.get_line_features(side)
    starts = geometry.get('window_starts')
    start = (int(starts[int(line['physical'][logical_index])]) if starts is not None
             else int(line['window_starts'][logical_index]))
    return tensor[0, :, start:start + config.window_width].numpy()
