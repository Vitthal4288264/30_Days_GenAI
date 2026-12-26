"""Day 22: bag-of-words features in pure Python.

A row is a dict from word index to count; a word that is absent counts as 0, so rows stay small.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

Row = dict[int, float]
_WORD = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Lower-cased runs of letters and digits: ``"USB-C 3.5mm"`` gives ``usb, c, 3, 5mm``."""
    return _WORD.findall(text.casefold())


class BagOfWords:
    """Learn a vocabulary from the training texts only, then count those words in any text.

    Words are ranked by how many texts hold them (ties alphabetically) and the top ``max_features`` are kept,
    so the same training texts always give the same columns. Words never seen in training are ignored later.
    """

    def __init__(self, max_features: int | None = 1000, min_df: int = 1, binary: bool = False) -> None:
        if min_df < 1:
            raise ValueError("min_df must be at least 1")
        if max_features is not None and max_features < 1:
            raise ValueError("max_features must be at least 1, or None for no limit")
        self.max_features, self.min_df, self.binary = max_features, min_df, binary
        self.vocabulary: dict[str, int] = {}

    def fit(self, texts: Iterable[str]) -> "BagOfWords":
        docs = Counter(word for text in texts for word in set(tokenize(text)))
        ranked = sorted((word for word, n in docs.items() if n >= self.min_df), key=lambda word: (-docs[word], word))
        self.vocabulary = {word: index for index, word in enumerate(ranked[: self.max_features])}
        return self

    def transform(self, texts: Iterable[str]) -> list[Row]:
        rows = []
        for text in texts:
            counts = Counter(self.vocabulary[word] for word in tokenize(text) if word in self.vocabulary)
            rows.append({index: 1.0 if self.binary else float(n) for index, n in counts.items()})
        return rows
