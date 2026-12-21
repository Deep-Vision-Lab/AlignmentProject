"""Line records from the existing loader, fixed split replay, and aligned image pairs."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from dataset import AlignmentDataset
from spatial_bpe.images import prepare_line

DEFAULT_SPLITS = Path(__file__).resolve().parents[1] / 'configs/splits/spatial_bpe_combined.json'
SPLITS = ('train', 'val', 'test')


def transcript(side):
    """Manifest text when present, otherwise the line's own text file."""
    if side.get('raw_text') is not None:
        return str(side['raw_text']).strip()
    return Path(side['text']).read_text(encoding='utf-8-sig').strip()


def load_split_records(roots, split_file=DEFAULT_SPLITS, allow_partial=False):
    """{split: [record]} for the saved IDs. Nothing outside the saved split is ever added."""
    roots = [Path(root) for root in roots]
    if len({root.name for root in roots}) != len(roots):
        raise ValueError('Dataset roots need distinct folder names')
    ids = json.loads(Path(split_file).read_text(encoding='utf-8'))['split_ids']
    names = {root.name for root in roots}
    known = {}
    for root in roots:
        if len(roots) > 1:
            break
        # The combined loader namespaces IDs; reproduce that for a single root.
        for record in AlignmentDataset(root, 'real', augment=False).records:
            known[f'{root.name}:{record["sample_id"]}'] = record
    if len(roots) > 1:
        known = {r['sample_id']: r for r in AlignmentDataset(tuple(map(str, roots)), 'real', augment=False).records}
    result, missing = {}, []
    for split in SPLITS:
        rows = []
        for identity in ids[split]:
            if identity.split(':', 1)[0] not in names:
                continue
            record = known.get(identity)
            if record is None:
                missing.append(identity)
                continue
            side = record['sides'][0]
            rows.append(dict(id=identity, book=identity.rsplit(':', 1)[0], image=side['image'],
                             bbox=side.get('bbox'), side=side))
        result[split] = rows
    if missing and not allow_partial:
        raise FileNotFoundError(f'{len(missing)} saved lines are unavailable, e.g. {missing[:3]}')
    return result, missing


class LineDataset(Dataset):
    """Images, blank masks in READING order, and transcripts for training."""

    def __init__(self, records, config, geometry):
        self.records, self.config, self.length = list(records), config, geometry.length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image, blank, geometry = prepare_line(record['image'], self.config, self.length, record['bbox'])
        return dict(image=image, blank=blank.flip(0) if self.config.rtl else blank,
                    text=transcript(record['side']), id=record['id'], geometry=geometry)


def collate(samples):
    return dict(image=torch.stack([s['image'] for s in samples]),
                blank=torch.stack([s['blank'] for s in samples]),
                **{key: [s[key] for s in samples] for key in ('text', 'id', 'geometry')})


def load_pairs(root, split_file=DEFAULT_SPLITS, catalog=None):
    """Aligned pairs with source-size masks and the saved split of each line.

    The returned pairs hold image and mask paths only; transcripts are never exposed.
    """
    root = Path(root)
    membership = {i: s for s, ids in json.loads(Path(split_file).read_text(encoding='utf-8'))['split_ids'].items()
                  for i in ids}
    pairs = []
    if (root / 'alignedPairs/manifest.json').is_file():
        rows = json.loads((root / 'alignedPairs/manifest.json').read_text(encoding='utf-8'))['pairs']
        for row in rows:
            sides = [dict(image=str(root / 'alignedPairs' / row[s]['image_file']),
                          mask=str(root / f'alignedPairs/mask{n}' / f'{row["pair_id"]}.png'),
                          line=f'{root.name}:{row[s]["book"]}:{row[s]["source_line_id"]}')
                     for n, s in ((1, 'a'), (2, 'b'))]
            pairs.append(dict(id=row['pair_id'], catalog='P3475_P400', sides=sides,
                              annotation='reviewed' if row['reviewed'] else 'unreviewed'))
    else:
        for name in ([catalog] if catalog else ['A_B', 'A_C', 'B_C']):
            a, b = name.split('_')
            with open(root / 'alignedPairs' / name / 'pairs.jsonl', encoding='utf-8') as handle:
                for row in map(json.loads, handle):
                    sides = [dict(image=str(root / row[s]['image_path']), mask=str(root / row[s]['mask_path']),
                                  line=f'{root.name}:Book{s}:{row[s]["line_id"]}') for s in (a, b)]
                    status = {row[s].get('mask_status') for s in (a, b)}
                    pairs.append(dict(id=row['pair_id'], catalog=name, sides=sides,
                                      annotation='manual' if status == {'MANUALLY_ANNOTATED'} else 'automatic'))
    for pair in pairs:
        pair['splits'] = tuple(membership.get(side['line']) for side in pair['sides'])
    return pairs


def select_pairs(pairs, split):
    """Only pairs whose two lines both belong to `split`, so no training line leaks in."""
    return [pair for pair in pairs if pair['splits'] == (split, split)]
