"""Word boundaries for the Quran books, whose transcripts have missing or misplaced spaces.

Letters are NEVER changed. A line is located in the complete Quran reference and only the
positions of the spaces are copied. A line whose boundaries cannot be established is refused.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from spatial_bpe.text import normalize_text

QURAN_BOOKS = {"ArabicData:BookA", "ArabicData:BookB", "ArabicData:BookC"}
REFERENCE = Path("DataSet/ArabicDataset/text_repair_references/quran_imlaei_simple_full.json")
MAX_WORD = 12  # longest word in the reference has 11 letters
MAX_EDITS = 0.15
SEED = 5
# Spelling variants compared as equal while searching. Every pair is one letter for one letter.
FOLD = str.maketrans("أإآىةؤئ", "ااايهوي")


def boundary_problem(text):
    """ى and ة only occur at the end of a word, so a following letter proves a missing space."""
    if any(a in "ىة" and b != " " for a, b in zip(text, text[1:])):
        return "word-final letter inside a word"
    if max(map(len, text.split()), default=0) > MAX_WORD:
        return "word too long, spaces are missing"
    return None


class QuranSpacing:
    def __init__(self, path=REFERENCE):
        verses = json.loads(Path(path).read_text(encoding="utf8"))["verses"]
        self.breaks, letters = set(), []
        for word in normalize_text(" ".join(v["text_imlaei_simple"] for v in verses)).split():
            self.breaks.add(len(letters))
            letters += word
        self.letters = "".join(letters).translate(FOLD)
        self.index = defaultdict(list)
        for i in range(len(self.letters) - SEED + 1):
            self.index[self.letters[i : i + SEED]].append(i)

    def candidates(self, query, count=3):
        votes = Counter()
        for i in range(len(query) - SEED + 1):
            for p in self.index.get(query[i : i + SEED], ()):
                votes[(p - i) // 8] += 1
        return [8 * bucket for bucket, _ in votes.most_common(count)]

    def align(self, query, start):
        """Whole query against a reference window with free ends. Returns (edits, reference index or None)."""
        low = max(0, start - 16)
        window = self.letters[low : start + len(query) + 24]
        rows = [[0] * (len(window) + 1)]
        for i, q in enumerate(query, 1):
            above, row = rows[-1], [i]
            for j, w in enumerate(window, 1):
                row.append(min(above[j - 1] + (q != w), above[j] + 1, row[-1] + 1))
            rows.append(row)
        i, j = len(query), min(range(len(window) + 1), key=rows[-1].__getitem__)
        edits, mapping = rows[-1][j], [None] * len(query)
        while i:
            if j and rows[i][j] == rows[i - 1][j - 1] + (query[i - 1] != window[j - 1]):
                i, j = i - 1, j - 1
                mapping[i] = low + j
            elif rows[i][j] == rows[i - 1][j] + 1:
                i -= 1
            else:
                j -= 1
        return edits, mapping

    def restore(self, text):
        """Return (respaced text, edits) or raise ValueError. Letters are identical by construction."""
        letters = text.replace(" ", "")
        query = letters.translate(FOLD)
        exact = self.letters.find(query)
        if exact >= 0:
            edits, mapping = 0, list(range(exact, exact + len(query)))
        else:
            found = [self.align(query, c) for c in self.candidates(query)]
            if not found:
                raise ValueError("not found in the Quran reference")
            edits, mapping = min(found, key=lambda item: item[0])
            if edits > MAX_EDITS * len(query):
                raise ValueError("too different from the Quran reference")
        result, last, gap = [letters[0]], mapping[0], mapping[0] is None
        for i in range(1, len(letters)):
            here = mapping[i]
            if here is None:
                gap = True
            else:
                if last is not None and any(b in self.breaks for b in range(last + 1, here + 1)):
                    # An extra letter beside a boundary, or edits on both sides of it: position unknown.
                    sure = query[i] == self.letters[here] or query[i - 1] == self.letters[last]
                    if gap or not sure:
                        raise ValueError("uncertain word boundary")
                    result.append(" ")
                last, gap = here, False
            result.append(letters[i])
        restored = "".join(result)
        assert restored.replace(" ", "") == letters
        return restored, edits
