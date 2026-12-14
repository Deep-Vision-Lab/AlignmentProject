"""Seeded, group-safe splits and dedicated augmentation-free validation views."""
from __future__ import annotations

import copy
from functools import partial
import math
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Sampler

from dataset import AlignmentDataset


class BalancedDomainSampler(Sampler):
    """Equal examples per training domain each epoch, with deterministic DDP sharding."""
    def __init__(self, dataset, seed=42, rank=0, world_size=1, batch_size=1):
        self.seed, self.rank, self.world_size, self.epoch = seed, rank, world_size, 0
        self.global_batch = world_size * batch_size
        self.groups = {}
        for index, record in enumerate(dataset.records):
            domains = {side.get('domain_id') or record.get('book_id')
                       for side in record['sides']}
            if len(domains) != 1 or None in domains:
                raise ValueError('Domain balancing requires one known manuscript/font domain per sample')
            self.groups.setdefault(next(iter(domains)), []).append(index)
        if len(self.groups) < 2:
            raise ValueError('Domain balancing requires at least two training domains')
        if self.global_batch < 2:
            raise ValueError('Mixed-font global batches require at least two samples')
        total = max(map(len, self.groups.values())) * len(self.groups)
        self.per_rank = math.ceil(total / self.global_batch) * batch_size

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.per_rank

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        pools = {key: rng.sample(pool, len(pool)) for key, pool in sorted(self.groups.items())}
        cursor = {key: 0 for key in pools}
        keys = list(pools)
        indices = []
        for position in range(self.per_rank * self.world_size):
            key = keys[position % len(keys)]
            pool = pools[key]
            indices.append(pool[cursor[key] % len(pool)])
            cursor[key] += 1
        return iter(indices[self.rank::self.world_size])


def collate_samples(samples, *, variable_images=False):
    for key in ('image', 'image2'):
        shapes = {tuple(s[key].shape) for s in samples if torch.is_tensor(s[key])}
        if len(shapes) > 1 and not variable_images:
            raise ValueError('Variable image sizes require per-line processing; collation never silently pads images')
    return {key: torch.stack(values) if all(torch.is_tensor(v) for v in values)
            and not (variable_images and key in {'image', 'image2', 'windows', 'windows2',
                                                  'window_valid_mask', 'window_valid_mask2'}) else values
            for key in samples[0] for values in [[s[key] for s in samples]]}


def _seed_worker(_worker):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def create_dataloaders(root, dataset_type='auto', train_ratio=.8, val_ratio=.1,
                       test_ratio=.1, split_mode='group', seed=42, batch_size=32,
                       num_workers=4, augment=True, *, split_ids=None, balance_books=True,
                       **dataset_options):
    """Build group-safe splits; book layouts take equal lines per selected book.

    Book balancing samples without replacement after splitting, so a line never
    crosses splits and a saved checkpoint can replay the exact selected IDs.
    """
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(r < 0 or not math.isfinite(r) for r in ratios) or not math.isclose(sum(ratios), 1., abs_tol=1e-9):
        raise ValueError('Split ratios must be nonnegative and sum to 1')
    if split_mode not in {'random', 'group', 'predefined'}:
        raise ValueError('split_mode must be random, group or predefined')
    dataset = AlignmentDataset(root, dataset_type, augment=False, **dataset_options)
    names = ('train', 'val', 'test')
    records = {name: [] for name in names}
    if split_ids is not None:
        by_id = {r['sample_id']: r for r in dataset.records}
        if len(by_id) != len(dataset):
            raise ValueError('Duplicate sample IDs')
        flat = [i for name in names for i in split_ids[name]]
        selected = set(flat)
        if (len(flat) != len(selected) or not selected <= set(by_id)
                or (selected != set(by_id) and not (dataset.source_layout in {'book_lines', 'book_flat', 'book_named', 'multi_book'}
                                                   and balance_books))):
            raise ValueError('Saved split IDs disagree with dataset population')
        records = {name: [by_id[i] for i in split_ids[name]] for name in names}
    elif split_mode == 'predefined':
        for r in dataset.records:
            if r['split'] not in names:
                raise ValueError(f'Missing/invalid predefined split: {r["sample_id"]}')
            records[r['split']].append(r)
    else:
        # Even random mode keeps repeated group IDs atomic. Random independent
        # line splitting must not separate the two sides of a synthetic sample.
        if dataset.source_layout in {'book_flat', 'book_named', 'multi_book'}:
            # Split pages within each book before equal-line subsampling. A
            # combined page shuffle can leave one split nearly book-empty.
            group_pools = [{r['group_id'] for r in dataset.records if r['book_id'] == book}
                           for book in dataset.selected_books]
        else:
            group_pools = [{r['group_id'] for r in dataset.records}]
        assigned = {}
        for index, pool in enumerate(group_pools):
            groups = sorted(pool)
            random.Random(seed + 1009 * index).shuffle(groups)
            first, second = int(len(groups) * train_ratio), int(len(groups) * (train_ratio + val_ratio))
            assigned.update({g: name for name, gs in zip(names, (groups[:first], groups[first:second], groups[second:]))
                             for g in gs})
        for r in dataset.records:
            records[assigned[r['group_id']]].append(r)
    if dataset.source_layout in {'book_lines', 'book_flat', 'book_named', 'multi_book'} and balance_books and split_ids is None and len(dataset.selected_books) > 1:
        # Balance each split separately, not only the overall population. This
        # avoids a train/validation/test view dominated by either book.
        for index, name in enumerate(names):
            per_book = [[r for r in records[name] if r['book_id'] == book]
                        for book in dataset.selected_books]
            take = min(map(len, per_book))
            rng = random.Random(seed + 1009 * index)
            selected = {r['sample_id'] for side in per_book for r in rng.sample(side, take)}
            records[name] = [r for r in records[name] if r['sample_id'] in selected]
    group_sets = [{r['group_id'] for r in records[name]} for name in names]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError('Data contract failure: group leakage across saved/predefined splits')
    loaders = []
    for index, name in enumerate(names):
        view = copy.copy(dataset)
        view.records = records[name]
        view.augment = bool(augment and name == 'train')
        view.evaluation_view = name != 'train'
        loader = DataLoader(view, batch_size=batch_size, shuffle=name == 'train' and len(view) > 0,
                            num_workers=num_workers, collate_fn=partial(
                                collate_samples, variable_images=dataset.preserve_aspect_ratio),
                            worker_init_fn=_seed_worker,
                            generator=torch.Generator().manual_seed(seed + index))
        loaders.append(loader)
    return tuple(loaders)
