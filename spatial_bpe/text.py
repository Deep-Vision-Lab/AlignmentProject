"""Training-only BPE tokenizer and a frozen orthonormal codebook. No trainable text parameters."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from torch import nn

from text_embedding import ARABIC_LETTERS, clean_alignment_tokens

PAD, UNK = '[PAD]', '[UNK]'
SPECIAL_TOKENS = (PAD, UNK)
NORMALIZATION = dict(
    function='text_embedding.clean_alignment_tokens', include_spaces=True, unicode='NFKC',
    keeps='Arabic-block letters, with hamza and other letter distinctions unchanged',
    removes='tatweel, marks, digits, punctuation, non-Arabic letters',
    whitespace='collapsed to single internal word boundaries; never a token')


def normalize_text(text):
    return ''.join(clean_alignment_tokens(text, include_spaces=True))


def train_bpe(texts, vocab_size=128, alphabet=ARABIC_LETTERS, min_frequency=2):
    """Fit on training transcripts only. Every alphabet letter is guaranteed a token."""
    lines = [line for line in map(normalize_text, texts) if line]
    if not lines:
        raise ValueError('BPE training requires nonempty transcripts')
    tokenizer = Tokenizer(models.BPE(unk_token=UNK))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.train_from_iterator(lines, trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=list(SPECIAL_TOKENS), min_frequency=min_frequency,
        initial_alphabet=list(alphabet), show_progress=False), length=len(lines))
    vocabulary = tokenizer.get_vocab()
    missing = [letter for letter in alphabet if letter not in vocabulary]
    if missing:
        raise ValueError(f'BPE vocabulary lacks required letters: {missing}')
    if len(vocabulary) != vocab_size:
        raise ValueError(f'BPE learned {len(vocabulary)} tokens, expected exactly {vocab_size}')
    return tokenizer


def orthonormal_codebook(count, dim=128, method='dct', seed=1234):
    """`count` exactly orthonormal rows, built in float64 without any optimization."""
    if not 1 <= count <= dim:
        raise ValueError(f'At most {dim} orthogonal vectors exist in {dim} dimensions, requested {count}')
    if method == 'dct':
        position = torch.arange(dim, dtype=torch.float64)[None] + .5
        frequency = torch.arange(count, dtype=torch.float64)[:, None]
        rows = torch.cos(math.pi * position * frequency / dim) * math.sqrt(2 / dim)
        rows[0] /= math.sqrt(2)
    elif method == 'qr':
        gaussian = torch.randn(dim, count, dtype=torch.float64,
                               generator=torch.Generator().manual_seed(seed))
        q, r = torch.linalg.qr(gaussian)
        rows = (q * torch.where(torch.diagonal(r) < 0, -1., 1.)).T  # unique sign convention
    else:
        raise ValueError('codebook method must be dct or qr')
    return rows.float()


def load_saved_tokenizer(serialized):
    """Read BPE artifacts from tokenizers versions with either merge encoding.

    Newer versions serialize a merge as ``[left, right]``; tokenizers 0.19
    expects ``"left right"``. These are the same ordered merge rules when
    neither token contains whitespace, as guaranteed by WhitespaceSplit.
    """
    payload = json.loads(serialized)
    model = payload.get('model', {})
    merges = model.get('merges', [])
    if merges and isinstance(merges[0], list):
        if any(not isinstance(pair, list) or len(pair) != 2 or
               any(not isinstance(token, str) or any(c.isspace() for c in token)
                   for token in pair) for pair in merges):
            raise ValueError('Cannot safely convert saved BPE merge rules')
        model['merges'] = [' '.join(pair) for pair in merges]
        serialized = json.dumps(payload, ensure_ascii=False)
    return Tokenizer.from_str(serialized)


class FrozenBPETargets(nn.Module):
    """Transcript -> BPE ids -> codebook rows. Holds one buffer and zero parameters."""

    def __init__(self, tokenizer, dim=128, method='dct', seed=1234, provenance=None):
        super().__init__()
        self.tokenizer = tokenizer
        vocabulary = tokenizer.get_vocab()
        self.pad_id, self.unk_id = vocabulary[PAD], vocabulary[UNK]
        self.id_to_token = {index: token for token, index in vocabulary.items()}
        content = sorted(index for index in self.id_to_token if index not in (self.pad_id, self.unk_id))
        self.token_to_row = {index: row for row, index in enumerate(content)}
        self.dim, self.method, self.seed = dim, method, seed
        self.provenance = dict(provenance or {})
        self.register_buffer('codebook', orthonormal_codebook(len(content), dim, method, seed))

    @property
    def content_tokens(self):
        return [self.id_to_token[index] for index in self.token_to_row]

    def encode(self, text):
        """Return ids, tokens, offsets into the normalized line, and every UNK surface."""
        line = normalize_text(text)
        encoded = self.tokenizer.encode(line, add_special_tokens=False)
        unknown = [line[a:b] for index, (a, b) in zip(encoded.ids, encoded.offsets) if index == self.unk_id]
        return dict(text=line, ids=list(encoded.ids), tokens=list(encoded.tokens),
                    offsets=list(encoded.offsets), unknown=unknown)

    def rows(self, ids):
        """Codebook rows; special tokens have no row and are refused, never remapped."""
        bad = [index for index in ids if index not in self.token_to_row]
        if bad:
            raise ValueError(f'Token ids without a codebook row: {[self.id_to_token.get(i, i) for i in bad]}')
        return torch.tensor([self.token_to_row[index] for index in ids], dtype=torch.long,
                            device=self.codebook.device)

    def forward(self, ids):
        return self.codebook[self.rows(ids)]

    def metadata(self):
        return dict(format='spatial_bpe_text_v1', vocab_size=self.tokenizer.get_vocab_size(),
                    dim=self.dim, method=self.method, seed=self.seed, normalization=NORMALIZATION,
                    pad_id=self.pad_id, unk_id=self.unk_id,
                    token_to_row={self.id_to_token[i]: r for i, r in self.token_to_row.items()},
                    codebook_sha256=hashlib.sha256(self.codebook.cpu().numpy().tobytes()).hexdigest(),
                    provenance=self.provenance)

    def state(self):
        """Everything a checkpoint needs to rebuild identical targets."""
        return dict(tokenizer=self.tokenizer.to_str(), codebook=self.codebook.cpu().clone(),
                    metadata=self.metadata())

    @classmethod
    def from_state(cls, state):
        meta = state['metadata']
        result = cls(load_saved_tokenizer(state['tokenizer']), meta['dim'], meta['method'],
                     meta['seed'], meta['provenance'])
        saved = torch.as_tensor(state['codebook'])
        # The stored rows are authoritative: math libraries may differ in the last bit.
        if saved.shape != result.codebook.shape or not torch.allclose(saved, result.codebook, atol=1e-5):
            raise ValueError('Saved codebook disagrees with its construction metadata')
        if {result.id_to_token[i]: r for i, r in result.token_to_row.items()} != meta['token_to_row']:
            raise ValueError('Saved token mapping disagrees with the tokenizer')
        result.codebook.copy_(saved)
        return result

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'tokenizer.json').write_text(self.tokenizer.to_str(pretty=True), encoding='utf-8')
        np.save(directory / 'codebook.npy', self.codebook.cpu().numpy())
        (directory / 'metadata.json').write_text(
            json.dumps(self.metadata(), ensure_ascii=False, indent=1), encoding='utf-8')

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        return cls.from_state(dict(
            tokenizer=(directory / 'tokenizer.json').read_text(encoding='utf-8'),
            codebook=torch.from_numpy(np.load(directory / 'codebook.npy')),
            metadata=json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))))


def codebook_report(codebook):
    """Orthogonality and centered covariance rank, measured in float64."""
    rows = codebook.detach().cpu().double()
    gram = rows @ rows.T
    off = gram - torch.diag(torch.diagonal(gram))
    singular = torch.linalg.svdvals(rows - rows.mean(0, keepdim=True))
    return dict(shape=list(rows.shape), max_norm_error=float((rows.norm(dim=1) - 1).abs().max()),
                max_cross_cosine=float(off.abs().max()),
                centered_rank=int((singular > 1e-5 * singular[0]).sum()))
