import json

import pytest
import torch

from dataloader import create_dataloaders
from test_dataset import make_synthetic, make_manifest, make_book_lines, make_book_c, make_flat_books, make_named_books


@pytest.mark.parametrize('ratios,counts', [((.8,.1,.1),(16,2,2)), ((.6,.2,.2),(12,4,4))])
def test_ratios_groups_and_augmentation(tmp_path, ratios, counts):
    root = make_synthetic(tmp_path)
    loaders = create_dataloaders(root, train_ratio=ratios[0], val_ratio=ratios[1],
                                test_ratio=ratios[2], num_workers=0)
    assert tuple(len(l.dataset) for l in loaders) == counts
    assert [l.dataset.augment for l in loaders] == [True, False, False]
    groups = [{r['group_id'] for r in l.dataset.records} for l in loaders]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    torch.testing.assert_close(loaders[1].dataset[0]['image'], loaders[1].dataset[0]['image'], rtol=0, atol=0)
    assert next(iter(loaders[0]))['image'].ndim == 4


def test_saved_membership_and_bad_ratios(tmp_path):
    root = make_synthetic(tmp_path)
    loaders = create_dataloaders(root, num_workers=0)
    ids = {name: [r['sample_id'] for r in l.dataset.records]
           for name,l in zip(('train','val','test'), loaders)}
    replay = create_dataloaders(root, num_workers=0, split_ids=ids, seed=99)
    assert [r['sample_id'] for r in replay[0].dataset.records] == ids['train']
    with pytest.raises(ValueError, match='sum to 1'):
        create_dataloaders(root, train_ratio=.9)
    ids['val'].append(ids['train'].pop())
    with pytest.raises(ValueError, match='group leakage'):
        create_dataloaders(root, split_ids=ids, num_workers=0)


def test_predefined_requires_labels(tmp_path):
    root = make_manifest(tmp_path)
    with pytest.raises(ValueError, match='predefined split'):
        create_dataloaders(root, split_mode='predefined', num_workers=0)
    manifest = root / 'dataset_manifest.jsonl'
    row = json.loads(manifest.read_text())
    row['split'] = 'valid'
    manifest.write_text(json.dumps(row) + '\n')
    loaders = create_dataloaders(root, split_mode='predefined', num_workers=0)
    assert [len(l.dataset) for l in loaders] == [0,2,0]


def test_arabic_data_balances_each_split_and_replays_saved_ids(tmp_path):
    root = make_book_lines(tmp_path / 'ArabicData')
    loaders = create_dataloaders(root, dataset_type='real', num_workers=0, seed=17)
    assert [len(loader.dataset) for loader in loaders] == [32, 4, 4]
    for loader in loaders:
        books = [r['book_id'] for r in loader.dataset.records]
        assert books.count('A') == books.count('B')
    groups = [{r['group_id'] for r in loader.dataset.records} for loader in loaders]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    ids = {name: [r['sample_id'] for r in loader.dataset.records]
           for name, loader in zip(('train', 'val', 'test'), loaders)}
    replay = create_dataloaders(root, dataset_type='real', num_workers=0, seed=999, split_ids=ids)
    assert [[r['sample_id'] for r in loader.dataset.records] for loader in replay] == list(ids.values())
    assert len(next(iter(loaders[0]))['book_id']) == 32


def test_book_c_only_group_split_and_replay(tmp_path):
    root = make_book_c(make_book_lines(tmp_path / 'ArabicData'))
    loaders = create_dataloaders(root, dataset_type='real', books=('C',), num_workers=0)
    assert [len(loader.dataset) for loader in loaders] == [9, 1, 2]
    ids = {name: [r['sample_id'] for r in loader.dataset.records]
           for name, loader in zip(('train', 'val', 'test'), loaders)}
    assert all(sample.startswith('BookC:') for values in ids.values() for sample in values)
    replay = create_dataloaders(root, dataset_type='real', books=('C',), num_workers=0,
                                split_ids=ids)
    assert [[r['sample_id'] for r in loader.dataset.records] for loader in replay] == list(ids.values())


def test_flat_books_balance_both_books_and_keep_pages_disjoint(tmp_path):
    root = make_flat_books(tmp_path / 'ArabicData2')
    loaders = create_dataloaders(root, dataset_type='real', books=('A', 'B'),
                                 num_workers=0, seed=42)
    assert [len(loader.dataset) for loader in loaders] == [96, 12, 12]
    for loader in loaders:
        books = [record['book_id'] for record in loader.dataset.records]
        assert books.count('A') == books.count('B')
    groups = [{record['group_id'] for record in loader.dataset.records} for loader in loaders]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    ids = {name: [record['sample_id'] for record in loader.dataset.records]
           for name, loader in zip(('train', 'val', 'test'), loaders)}
    replay = create_dataloaders(root, dataset_type='real', books=('A', 'B'),
                                num_workers=0, seed=999, split_ids=ids)
    assert [[record['sample_id'] for record in loader.dataset.records]
            for loader in replay] == list(ids.values())
    assert [loader.dataset.augment for loader in loaders] == [True, False, False]


def test_flat_books_can_train_on_all_page_split_lines(tmp_path, monkeypatch):
    from collections import Counter
    from parameters import Config
    from train import build_loaders, main

    root = make_flat_books(tmp_path / 'ArabicData2')
    loaders = build_loaders(root, Config(dataset_type='real', balance_books=False, num_workers=0),
                            books=('A', 'B'))
    assert [len(loader.dataset) for loader in loaders] == [120, 15, 15]
    assert Counter(r['book_id'] for r in loaders[0].dataset.records) == {'A': 48, 'B': 72}
    assert sum(len(loader.dataset) for loader in loaders) == 150

    def check_flag(config):
        assert config.balance_books is False
        raise RuntimeError('parsed no-balance flag')
    monkeypatch.setattr('train.validate_objective', check_flag)
    with pytest.raises(RuntimeError, match='parsed no-balance flag'):
        main(['--dataset', str(root), '--run-name', 'parse_only', '--no-balance-books'])


def test_named_books_balance_replay_and_keep_pages_disjoint(tmp_path):
    from collections import Counter
    from parameters import Config
    from train import build_loaders

    root = make_named_books(tmp_path / 'ArabicData2')
    loaders = create_dataloaders(root, dataset_type='real', num_workers=0, seed=42)
    assert [len(loader.dataset) for loader in loaders] == [64, 8, 8]
    for loader in loaders:
        counts = Counter(r['book_id'] for r in loader.dataset.records)
        assert counts['P3475'] == counts['P400']
    groups = [{r['group_id'] for r in loader.dataset.records} for loader in loaders]
    assert all(not groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3))
    ids = {name: [r['sample_id'] for r in loader.dataset.records]
           for name, loader in zip(('train', 'val', 'test'), loaders)}
    replay = build_loaders(root, Config(dataset_type='real', num_workers=0, split_seed=999), ids)
    assert [[r['sample_id'] for r in loader.dataset.records] for loader in replay] == list(ids.values())
    assert replay[0].dataset.selected_books == ('P3475', 'P400')


def test_combined_arabic_roots_and_spaced_named_folders(tmp_path):
    from collections import Counter
    from parameters import Config
    from train import build_loaders

    first = make_book_c(make_book_lines(tmp_path / 'ArabicData'))
    second = make_named_books(tmp_path / 'ArabicData2')
    (second / 'P3475').rename(second / 'Book A')
    (second / 'P400').rename(second / 'Book B')
    config = Config(dataset_type='real', additional_datasets=str(second), num_workers=0)
    loaders = build_loaders(first, config)
    assert loaders[0].dataset.source_layout == 'multi_book'
    assert set(loaders[0].dataset.selected_books) == {
        'ArabicData:A', 'ArabicData:B', 'ArabicData:C',
        'ArabicData2:P3475', 'ArabicData2:P400'}
    for loader in loaders:
        counts = Counter(record['book_id'] for record in loader.dataset.records)
        assert len(set(counts.values())) <= 1
    groups = [{r['group_id'] for r in loader.dataset.records} for loader in loaders]
    assert all(not groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3))
    ids = {name: [r['sample_id'] for r in loader.dataset.records]
           for name, loader in zip(('train', 'val', 'test'), loaders)}
    replay = build_loaders(first, config, ids)
    assert [[r['sample_id'] for r in loader.dataset.records] for loader in replay] == list(ids.values())
    assert all(side['domain_id'].startswith(('ArabicData:', 'ArabicData2:'))
               for loader in replay for record in loader.dataset.records for side in record['sides'])
    all_lines = build_loaders(first, Config(dataset_type='real', additional_datasets=str(second),
                                            balance_books=False, num_workers=0))
    from dataset import AlignmentDataset
    expected = len(AlignmentDataset(first, dataset_type='real', books=('A', 'B', 'C'))) + \
        len(AlignmentDataset(second, dataset_type='real'))
    assert sum(len(loader.dataset) for loader in all_lines) == expected
    assert sum(len(loader.dataset) for loader in all_lines) > sum(len(loader.dataset) for loader in loaders)
