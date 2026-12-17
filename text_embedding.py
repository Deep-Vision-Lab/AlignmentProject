"""Legacy seeded-random and experimental fixed-DCT character embeddings.

The legacy class keeps its historical mapping and LayerNorm behavior. The DCT
class supplies orthogonal fixed directions for a declared Arabic inventory.
Space is index 0, padding index 1; neither is an unknown-character token.
"""
import unicodedata
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


ARABIC_LETTERS = 'ءآأؤإئابتثجحخدذرزسشصضطظعغفقكلمنهويىة'


def dct_character_basis(embedding_dim=96, inventory=ARABIC_LETTERS):
    """Orthonormal DCT-II columns for the fixed Arabic inventory and space."""
    alphabet = tuple(dict.fromkeys(' ' + inventory))
    if len(alphabet) > embedding_dim or len(alphabet) < 2:
        raise ValueError('DCT character inventory must fit the embedding dimension')
    positions = torch.arange(embedding_dim, dtype=torch.float64)[:, None]
    frequencies = torch.arange(len(alphabet), dtype=torch.float64)[None, :]
    basis = torch.cos(math.pi * (positions + .5) * frequencies / embedding_dim)
    basis[:, 0] *= math.sqrt(1 / embedding_dim)
    basis[:, 1:] *= math.sqrt(2 / embedding_dim)
    return alphabet, basis.float()


def clean_letters(text):
    """NFKC, Arabic Unicode letters only; omit tatweel, spaces, marks and digits."""
    return [c for c in unicodedata.normalize('NFKC', str(text))
            if c != 'ـ' and unicodedata.category(c).startswith('L')
            and any(lo <= ord(c) <= hi for lo, hi in
                    ((0x600,0x6ff),(0x750,0x77f),(0x8a0,0x8ff),(0xfb50,0xfdff),(0xfe70,0xfeff)))]


def clean_alignment_tokens(text, include_spaces=False):
    """Arabic letters in reading order, with optional single internal spaces.

    Only transcript whitespace supplies boundaries. Punctuation and manuscript
    white pixels never create guessed spaces. Padding remains a separate token.
    """
    if not include_spaces:
        return clean_letters(text)
    tokens, pending_space = [], False
    for char in unicodedata.normalize('NFKC', str(text)):
        if char.isspace():
            pending_space = bool(tokens)
        elif clean_letters(char):
            if pending_space:
                tokens.append(' ')
            tokens.append(char)
            pending_space = False
    return tokens


def restore_transcript_spaces(positive_text, candidate_letters):
    """Keep annotated boundaries while replacing/reordering only letter slots."""
    original = clean_alignment_tokens(positive_text, include_spaces=True)
    candidate = clean_letters(candidate_letters)
    if sum(token != ' ' for token in original) != len(candidate):
        raise ValueError('Negative transcript must preserve normalized letter length')
    iterator = iter(candidate)
    return ''.join(' ' if token == ' ' else next(iterator) for token in original)


def read_side_text(side):
    """Read a line transcript, including an ArabicData manifest fallback."""
    if side.get('text'):
        return Path(side['text']).read_text(encoding='utf-8-sig').strip()
    if side.get('raw_text') is not None:
        return str(side['raw_text']).strip()
    raise ValueError(f'Line has neither text file nor raw_text: {side.get("image")}')


def fit_letter_prior(records, inventory='', include_spaces=False):
    """Laplace-smoothed TRAIN-token counts, including space only when requested."""
    from collections import Counter
    counts, seen = Counter(), set()
    for record in records:
        for side in record['sides']:
            # A manifest-supplied transcript belongs to its own physical line,
            # just as each ordinary text file does. Never try to open "None".
            key = side['text'] if side.get('text') else ('manifest', side['image'])
            if key not in seen:
                counts.update(clean_alignment_tokens(read_side_text(side), include_spaces))
                seen.add(key)
    vocabulary = list(dict.fromkeys((' ' if include_spaces else '') +
                                     (inventory or ARABIC_LETTERS + ''.join(sorted(counts)))))
    total = sum(counts[c] + 1 for c in vocabulary)
    return dict(vocabulary=vocabulary, prior=[(counts[c]+1)/total for c in vocabulary],
                source='training-only Laplace(add-one)', transcript_files=len(seen),
                character_count=sum(counts.values()))


class OrthogonalCharEmbedding(nn.Module):
    SPACE_TOKEN_IDX = 0
    PAD_TOKEN_IDX = 1

    def __init__(self, embedding_dim=128, vocab_size=65536, seed=1234):
        super().__init__()
        if vocab_size < 2304 or embedding_dim < 1:
            raise ValueError('Require positive dimension and vocabulary covering normalized Arabic')
        self.embedding_dim, self.vocab_size, self.seed = embedding_dim, vocab_size, seed
        generator = torch.Generator().manual_seed(seed)
        weights = F.normalize(torch.randn(vocab_size, embedding_dim, generator=generator), dim=-1)
        weights[self.PAD_TOKEN_IDX].zero_()
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=True, padding_idx=self.PAD_TOKEN_IDX)

    def char_to_index(self, char):
        return self.SPACE_TOKEN_IDX if char == ' ' else ord(char) % (self.vocab_size - 2) + 2

    def encode(self, text):
        indices = torch.tensor([self.char_to_index(c) for c in text], dtype=torch.long,
                               device=self.embedding.weight.device)
        return self(indices)

    def encode_batch(self, texts):
        indices = torch.full((len(texts), max(map(len, texts), default=0)), self.PAD_TOKEN_IDX,
                             dtype=torch.long, device=self.embedding.weight.device)
        for row, text in enumerate(texts):
            indices[row, :len(text)] = torch.tensor([self.char_to_index(c) for c in text],
                                                   device=indices.device, dtype=torch.long)
        return self(indices), indices != self.PAD_TOKEN_IDX

    def forward(self, value):
        if isinstance(value, str):
            return self.encode(value)
        vectors = self.embedding(value)
        return F.normalize(F.layer_norm(vectors, (self.embedding_dim,)), dim=-1)


class DCTCharEmbedding(OrthogonalCharEmbedding):
    """Fixed exact-orthogonal Arabic/space codebook; PAD is a zero vector."""

    def __init__(self, embedding_dim=96, vocab_size=4096, seed=1234,
                 inventory=ARABIC_LETTERS):
        super().__init__(embedding_dim, vocab_size, seed)
        self.alphabet, basis = dct_character_basis(embedding_dim, inventory)
        self._supported = set(self.alphabet)
        weights = torch.zeros(vocab_size, embedding_dim)
        indices = [super(DCTCharEmbedding, self).char_to_index(c) for c in self.alphabet]
        if len(set(indices)) != len(indices):
            raise ValueError('DCT alphabet has colliding vocabulary indices')
        weights[indices] = basis.T
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=True,
                                                    padding_idx=self.PAD_TOKEN_IDX)

    def char_to_index(self, char):
        if char not in self._supported:
            raise ValueError(f'Character {char!r} is outside fixed DCT inventory')
        return super().char_to_index(char)

    def forward(self, value):
        if isinstance(value, str):
            return self.encode(value)
        return self.embedding(value)


def build_text_embedding(config):
    dim = config.character_projection_dim if config.alignment_embedding == 'character' else config.embedding_dim
    if getattr(config, 'text_embedding_mode', 'random') == 'dct':
        return DCTCharEmbedding(dim, config.text_vocab_size, config.text_embedding_seed,
                                config.alphabet_inventory or ARABIC_LETTERS)
    return OrthogonalCharEmbedding(dim, config.text_vocab_size, config.text_embedding_seed)
