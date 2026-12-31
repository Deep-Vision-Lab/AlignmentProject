import json
from pathlib import Path

import pytest
import torch

from spatial_bpe.text import (ARABIC_LETTERS, FrozenBPETargets, codebook_report, normalize_text,
                              orthonormal_codebook, train_bpe, load_saved_tokenizer)

LINES = ['وتاليفه على اتقانه ورصانه ابوابه وعجائبه وحسن', 'اولئكعلىهدىمنربهمواولئكهمالمفلحون',
         'وقضاء حاجتك وانه ليعرض الي ان الامر الذي قدمت له هو غير ما يظهر منك فقال'] * 4


@pytest.fixture(scope='module')
def targets():
    return FrozenBPETargets(train_bpe(LINES, vocab_size=64))


@pytest.mark.parametrize('method', ['dct', 'qr'])
def test_codebook_is_orthonormal_with_expected_rank(method):
    book = orthonormal_codebook(126, 128, method)
    report = codebook_report(book)
    assert report['shape'] == [126, 128]
    assert report['max_norm_error'] < 1e-6 and report['max_cross_cosine'] < 1e-6
    assert report['centered_rank'] == 125  # centering removes exactly one direction
    assert torch.equal(book, orthonormal_codebook(126, 128, method))


def test_more_tokens_than_dimensions_is_refused():
    with pytest.raises(ValueError, match='At most 128'):
        orthonormal_codebook(129, 128)


def test_full_alphabet_and_no_whitespace_token(targets):
    assert set(ARABIC_LETTERS) <= set(targets.content_tokens)
    assert not any(any(c.isspace() for c in token) for token in targets.content_tokens)
    assert len(targets.content_tokens) == 62 == len(targets.codebook)


def test_tokens_respect_word_boundaries_and_rebuild_the_line(targets):
    for text in LINES[:3]:
        out = targets.encode(text)
        assert ''.join(out['tokens']) == normalize_text(text).replace(' ', '')
        assert all(out['text'][a:b] == token for token, (a, b) in zip(out['tokens'], out['offsets']))


def test_each_token_has_its_own_row_and_nothing_trains(targets):
    assert sorted(targets.token_to_row.values()) == list(range(62))
    assert list(targets.parameters()) == [] and not targets.codebook.requires_grad
    ids = targets.encode(LINES[0])['ids']
    assert targets(ids).shape == (len(ids), 128)
    cosine = targets(ids) @ targets(ids).T
    same = torch.tensor(ids)[:, None] == torch.tensor(ids)[None]
    torch.testing.assert_close(cosine, same.float(), atol=1e-6, rtol=0)


def test_special_tokens_never_receive_content_vectors(targets):
    for index in (targets.pad_id, targets.unk_id):
        with pytest.raises(ValueError, match='without a codebook row'):
            targets([index])
    out = targets.encode('كتابپ')  # Persian peh is outside the inventory
    assert out['unknown'] == ['پ'] and targets.unk_id in out['ids']


def test_hamza_distinctions_survive_normalization():
    assert normalize_text('أإآاء ؤئ') == 'أإآاء ؤئ'


def test_artifact_and_checkpoint_round_trip(targets, tmp_path):
    targets.save(tmp_path)
    for restored in (FrozenBPETargets.load(tmp_path), FrozenBPETargets.from_state(targets.state())):
        assert torch.equal(restored.codebook, targets.codebook)
        assert restored.encode(LINES[0]) == targets.encode(LINES[0])
        assert restored.metadata() == targets.metadata()


def test_saved_pair_merge_artifact_loads_on_installed_tokenizers():
    artifact = Path(__file__).resolve().parents[1] / 'configs/spatial_bpe'
    targets = FrozenBPETargets.load(artifact)
    assert targets.metadata()['vocab_size'] == 128
    assert not targets.encode(LINES[0])['unknown']


def test_pair_merge_conversion_preserves_tokenization(targets):
    source = json.loads(targets.tokenizer.to_str())
    source['model']['merges'] = [merge.split(' ', 1) for merge in source['model']['merges']]
    restored = load_saved_tokenizer(json.dumps(source, ensure_ascii=False))
    for line in LINES[:3]:
        expected = targets.tokenizer.encode(normalize_text(line))
        actual = restored.encode(normalize_text(line))
        assert (actual.ids, actual.tokens, actual.offsets) == (expected.ids, expected.tokens, expected.offsets)
