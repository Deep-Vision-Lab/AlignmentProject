import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from notebooks.synthetic_pairs import perfect_segments, phrase_columns, shared_letters, shared_phrases, synthetic_pairs


def test_shared_phrases_are_whole_words_and_leave_other_text():
    texts = ['one two three four five', 'zzz two three four quick', 'two three four', 'two three fourth zero one']
    found = shared_phrases(texts)
    assert [f[:2] for f in found] == [(0, 1)]
    _, _, a, b = found[0]
    assert texts[0][slice(*a)] == texts[1][slice(*b)] == 'two three four'


def test_shared_text_continues_through_small_spelling_differences():
    a, b = 'واذ يرفع ابرهيم القواعد من البيت واسمعيل ربنا تقبل منا انك', 'امنلبيت اوسمعيل ربنا تقبل منا انك انت السميع العليم'
    (_, _, x, y), = shared_phrases([a, b])
    assert a[slice(*x)] == 'من البيت واسمعيل ربنا تقبل منا انك'
    assert b[slice(*y)] == 'امنلبيت اوسمعيل ربنا تقبل منا انك'
    assert shared_letters('abc', 'xyz')[0] == 0


def test_perfect_segments_are_normalized_means_of_true_tokens():
    generator = torch.Generator().manual_seed(0)
    codebook = F.normalize(torch.randn(5, 8, generator=generator), dim=1)
    tokens = F.one_hot(torch.tensor([0, 0, 1, 4, 3, 3, 2]), 5).float()
    tokens[3] = 0  # paper
    result = perfect_segments(tokens, codebook, 1, 4)
    for end in range(7):
        for d in range(1, min(4, end + 1) + 1):
            expected = F.normalize((tokens[end - d + 1:end + 1] @ codebook).sum(0), dim=0)
            assert torch.allclose(result[end, d - 1], expected, atol=1e-5)


def test_masks_cover_exactly_the_shared_phrase(tmp_path):
    texts = ['aa bb cc dd', 'xx aa bb cc', 'pp qq rr ss', 'aa bb cc tt']
    (tmp_path / 'images').mkdir(), (tmp_path / 'masks').mkdir()
    rows = []
    for source, text in enumerate(texts):
        for font in range(3):
            uid = f'{source}_{font}'
            owner = np.zeros((8, 80), np.uint8)
            for k in range(4):  # right to left, 10 inked columns per word
                owner[2:6, 80 - 20 * k - 15:80 - 20 * k - 5] = k + 1
            Image.fromarray(owner).save(tmp_path / 'masks' / f'{uid}.png')
            Image.fromarray(np.where(owner, 0, 255).astype(np.uint8)).save(tmp_path / 'images' / f'{uid}.png')
            rows.append(dict(uid=uid, source=str(source), font=font, text=text, occurrences=[1, 2, 3, 4],
                             offsets=[[3 * k, 3 * k + 2] for k in range(4)]))
    assert phrase_columns(tmp_path, rows[0], (0, 8)) == (25, 75)
    # A second phrase, so that lines without a common word exist.
    extra = [dict(r, source='4', text='zz pp qq rr') for r in rows[6:9]]
    pairs = synthetic_pairs(tmp_path, rows + extra, tmp_path / 'pairs')
    for name, group in pairs.items():
        for pair in group:
            a, b = (side['row'] for side in pair['sides'])
            assert a['source'] != b['source'] and (a['font'] == b['font']) == (name == 'Same font')
            for side in pair['sides']:
                mask = np.asarray(Image.open(side['mask'])).any(0)
                if name == 'Unrelated lines':
                    assert not mask.any() and not set(a['text'].split()) & set(b['text'].split())
                else:
                    at = side['row']['text'].index(side['shared'])
                    x0, x1 = phrase_columns(tmp_path, side['row'], (at, at + len(side['shared'])))
                    assert mask[x0:x1].all() and mask.sum() == x1 - x0
