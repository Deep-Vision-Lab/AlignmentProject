"""Direct visual-cosine evaluation for the T1/T2 notebooks.

Transcriptions and text embeddings never enter the matcher. Only explicitly
saved pair masks are scored; inferred transcript-based masks are excluded.
"""
from dataclasses import replace
import copy
import hashlib
import json
from pathlib import Path
import random
import zipfile

import numpy as np
import torch

from evaluation_utils import (EvaluationSession, _side_key, arabic_data_pairs,
                              load_evaluation_checkpoint)
from train import build_loaders


DIRECT_COSINE_SETTINGS = dict(similarity_mode='cosine',
                              candidate_similarity_mode='cosine',
                              verify_with_letter_evidence=False)


def prepare_arabicdata_reviewed_subset(dataset, seed=42, count=16):
    """Extract a fixed page-diverse set of reviewed A/B pairs from the archive."""
    root = Path(dataset)
    archive = root / 'alignedPairs.zip'
    if not archive.is_file() or (root / 'alignedPairs/A_B').is_dir():
        return root
    if count < 1:
        raise ValueError('Reviewed archive subset count must be positive')
    with zipfile.ZipFile(archive) as packed:
        archive_signature = hashlib.sha256(json.dumps(
            [(entry.filename, entry.CRC, entry.file_size) for entry in packed.infolist()],
            separators=(',', ':')).encode()).hexdigest()
    identity = archive_signature[:12]
    cache = root.parent.parent / 'Results/Evaluation' / f'arabicdata_reviewed_{identity}_{seed}_{count}'
    manifest = cache / 'subset.json'
    if manifest.is_file():
        return cache
    with zipfile.ZipFile(archive) as packed:
        rows = [json.loads(line) for line in packed.read('alignedPairs/A_B/pairs.jsonl').splitlines()
                if line]
        eligible = [row for row in rows if all(row[side].get('mask_status') == 'MANUALLY_ANNOTATED'
                                              for side in ('A', 'B'))]
        random.Random(seed).shuffle(eligible)
        chosen, pages = [], set()
        for row in eligible:
            page = row.get('source_pair_id')
            if page not in pages:
                chosen.append(row)
                pages.add(page)
                if len(chosen) == count:
                    break
        if len(chosen) < count:
            chosen.extend(row for row in eligible if row not in chosen)
            chosen = chosen[:count]
        if not chosen:
            raise ValueError('Archive has no manually annotated A/B pairs')
        names = set(packed.namelist())
        for row in chosen:
            stem = row['pair_id']
            for side in ('A', 'B'):
                for folder, suffix in (('images', 'png'), ('texts', 'txt'),
                                       ('BoundingBoxes', 'json'), ('masks', 'png')):
                    member = f'alignedPairs/A_B/{folder}{side}/{stem}.{suffix}'
                    if member not in names:
                        raise FileNotFoundError(f'Missing archived pair asset: {member}')
                    target = cache / member
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(packed.read(member))
        target = cache / 'alignedPairs/A_B/pairs.jsonl'
        target.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in chosen) + '\n')
    cache.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(dict(archive=str(archive.resolve()), archive_directory_sha256=archive_signature,
                                        pair_ids=[row['pair_id'] for row in chosen], seed=seed,
                                        mask_status='MANUALLY_ANNOTATED'), indent=2))
    return cache


class ArabicDataTransferSession(EvaluationSession):
    """Use ArabicData's own group-safe split for out-of-dataset transfer."""

    def __init__(self, checkpoint, dataset, split='val', device='cpu', seed=42,
                 settings=None, negative_count=0):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.dataset_path = Path(dataset).expanduser().resolve()
        self.device = torch.device(device)
        self.model, self._text_encoder, saved_config, self.saved = load_evaluation_checkpoint(
            self.checkpoint, self.device)
        self.config = replace(saved_config, augmentation=False, num_workers=0,
                              additional_datasets='', balance_books=False)
        self.model.eval()
        self.split, self.seed = split, seed
        self.settings = dict(DIRECT_COSINE_SETTINGS, **(settings or {}))
        loaders = build_loaders(str(self.dataset_path), self.config, books=('A', 'B'))
        self.views = {name: loader.dataset for name, loader in zip(('train', 'val', 'test'), loaders)}
        if split == 'all':
            self.view = copy.copy(self.views['train'])
            self.view.records = [record for view in self.views.values() for record in view.records]
        else:
            self.view = self.views[split]
        self.split_sizes = {name: len(view) for name, view in self.views.items()}
        catalog_root = prepare_arabicdata_reviewed_subset(self.dataset_path, seed, 16)
        self.pairs, self.line_aliases, self.folder_summary = arabic_data_pairs(
            catalog_root, self.view.records, negative_count, seed)
        self.allowed = {_side_key(side): dict(side=side, group_id=record['group_id'],
                                              pair_ids=set(), anchors=set())
                        for record in self.view.records for side in record['sides']}
        self.feature_cache = {}
        self.metric_cache = {}
        from dataset import file_hash
        self.checkpoint_sha256 = file_hash(self.checkpoint)


def open_direct_cosine_session(checkpoint, dataset, split='val', device='cpu', seed=42,
                               negative_count=0, settings=None):
    root = Path(dataset)
    if (root / 'BookA/lines.jsonl').is_file():
        return ArabicDataTransferSession(checkpoint, root, split, device, seed,
                                         settings, negative_count)
    return EvaluationSession(checkpoint, root, split, device, seed,
                             settings=dict(DIRECT_COSINE_SETTINGS, **(settings or {})),
                             construct_negatives=negative_count > 0,
                             negative_count=negative_count)


def has_reviewed_masks(pair):
    return all(row.get('mask') and Path(row['mask']).is_file()
               for row in pair.get('annotations', ()))


def evaluate_direct_cosine(session, max_pairs=16, seed=42):
    """Evaluate one fixed seeded pair list; never infer labels from text."""
    if session.settings.get('similarity_mode') != 'cosine' or session.settings.get('candidate_similarity_mode') != 'cosine':
        raise ValueError('Direct cosine evaluation requires cosine for both matcher stages')
    if session.settings.get('verify_with_letter_evidence'):
        raise ValueError('Text evidence is forbidden in this evaluation')
    pairs = sorted(session.pairs, key=lambda p: p['sample_id'])
    if max_pairs > 0 and len(pairs) > max_pairs:
        pairs = sorted(random.Random(seed).sample(pairs, max_pairs), key=lambda p: p['sample_id'])
    rows, examples = [], []
    for pair in pairs:
        if has_reviewed_masks(pair):
            result = session.evaluate_pair(pair, 'character')
            metrics = result['metrics']
            reviewed = True
        else:
            result = session.predict_pair(pair, 'character')
            metrics = {}
            reviewed = False
        cosine = np.asarray(result['cosine'])
        rows.append(dict(sample_id=pair['sample_id'], dataset=session.dataset_path.name,
                         target=pair.get('target'), reviewed_mask=reviewed,
                         candidate_count=len(result['match'].get('candidates', [])),
                         region_count=len(result['match']['regions']),
                         cosine_mean=float(cosine.mean()) if cosine.size else None,
                         cosine_max=float(cosine.max()) if cosine.size else None,
                         **{key: value for key, value in metrics.items()
                            if key in {'pair_mean_iou', 'pair_mean_dice', 'a_iou', 'b_iou',
                                       'a_dice', 'b_dice', 'a_precision', 'b_precision',
                                       'a_recall', 'b_recall'}}))
        if reviewed:
            rows[-1]['pair_mean_precision'] = (metrics['a_precision'] + metrics['b_precision']) / 2
            rows[-1]['pair_mean_recall'] = (metrics['a_recall'] + metrics['b_recall']) / 2
            rows[-1]['any_predicted_foreground'] = any(np.asarray(mask).any()
                                                        for mask in result['masks'])
        examples.append(result)
    return rows, examples


def save_direct_cosine_results(rows, output_dir, checkpoint, session):
    import csv
    from dataclasses import asdict
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with (output / 'pairs.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    positive = [row for row in rows if row['reviewed_mask'] and row['target'] == 1]
    negative = [row for row in rows if row['reviewed_mask'] and row['target'] == 0]
    summary = dict(checkpoint=str(Path(checkpoint).resolve()),
                   checkpoint_sha256=session.checkpoint_sha256,
                   dataset=str(session.dataset_path), split=session.split,
                   model_config=asdict(session.config),
                   matcher_settings=session.settings,
                   pair_ids=[row['sample_id'] for row in rows],
                   evaluated_pairs=len(rows), reviewed_mask_pairs=sum(row['reviewed_mask'] for row in rows),
                   reviewed_positive_pairs=len(positive), reviewed_negative_pairs=len(negative),
                   positive_metrics={key: float(np.mean([row[key] for row in positive])) if positive else None
                                     for key in ('pair_mean_iou', 'pair_mean_dice',
                                                 'pair_mean_precision', 'pair_mean_recall')},
                   negative_pair_fpr=(sum(row['any_predicted_foreground'] for row in negative) / len(negative)
                                      if negative else None),
                   mean_cosine=float(np.mean([row['cosine_mean'] for row in rows
                                              if row['cosine_mean'] is not None])) if rows else None)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
    return summary
