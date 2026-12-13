"""Day 15: the two general chunkers (the heading-aware one is in ``headings``).

``fixed_chunks`` cuts blindly; ``recursive_chunks`` cuts at the coarsest natural break that fits.
Chunks come from ``core``: each is an exact slice of the text. Standard library only.
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

from .core import Chunk, check_options, make_chunks

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ")  # paragraph, line, sentence, word: coarse to fine


def fixed_chunks(text: str, size: int = 500, overlap: int = 50, unit: str = "chars", source: str = "") -> list[Chunk]:
    """Windows of ``size`` characters (or whitespace-separated words) that each repeat ``overlap`` of the last one.

    Blind to meaning: a window can start or stop in the middle of a word or a sentence.
    """
    check_options(text, size, overlap)
    if unit == "chars":
        count, span = len(text), lambda a, b: (a, b)
    elif unit == "words":
        words = [m.span() for m in re.finditer(r"\S+", text)]
        count, span = len(words), lambda a, b: (words[a][0], words[b - 1][1])
    else:
        raise ValueError(f"unit must be 'chars' or 'words', got {unit!r}")
    spans, first = [], 0
    while first < count:
        last = min(first + size, count)
        spans.append(span(first, last))
        if last == count:
            break
        first += size - overlap
    return make_chunks(text, spans, source)


def _cut(text: str, start: int, end: int, sep: str) -> list[tuple[int, int]]:
    """Split [start, end) after each ``sep``, keeping the separator with the piece before it."""
    spans, pos = [], start
    while (found := text.find(sep, pos, end)) >= 0 and found + len(sep) < end:
        spans.append((pos, found + len(sep)))
        pos = found + len(sep)
    return spans + [(pos, end)]


def _hard_cut(text: str, start: int, end: int, size: int, length: Callable[[str], int]) -> list[tuple[int, int]]:
    """Last resort when no separator is left: the longest prefix that fits, again and again."""
    spans = []
    while start < end:
        low, high = start + 1, end
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if length(text[start:middle]) <= size else (low, middle - 1)
        spans.append((start, low))
        start = low
    return spans


def _pieces(text, start, end, size, seps, length) -> list[tuple[int, int]]:
    """Cut [start, end) at the coarsest separator that works, so that every piece is at most ``size`` long."""
    if length(text[start:end].strip()) <= size:
        return [(start, end)]
    for level, sep in enumerate(seps):
        spans = _cut(text, start, end, sep) if sep else []
        if len(spans) > 1:
            return [piece for a, b in spans for piece in _pieces(text, a, b, size, seps[level + 1:], length)]
    return _hard_cut(text, start, end, size, length)


def _merge(text, pieces, size, overlap, length) -> list[tuple[int, int]]:
    """Join neighbouring pieces up to ``size``. A new chunk starts with the last pieces of the old one, up to ``overlap``.

    Lengths are taken on the trimmed text, because that is what a chunk holds (a piece keeps its trailing separator).
    """
    chunks, members = [], []
    for piece in pieces:
        if members and length(text[members[0][0]:piece[1]].strip()) > size:
            chunks.append((members[0][0], members[-1][1]))
            keep = len(members)
            while keep and length(text[members[keep - 1][0]:members[-1][1]].strip()) <= overlap:
                keep -= 1
            members = members[keep:]
            while members and length(text[members[0][0]:piece[1]].strip()) > size:
                members = members[1:]
        members.append(piece)
    return chunks + ([(members[0][0], members[-1][1])] if members else [])


def recursive_chunks(text: str, size: int = 500, overlap: int = 50, separators: Sequence[str] = DEFAULT_SEPARATORS,
                     length: Callable[[str], int] = len, source: str = "") -> list[Chunk]:
    """Cut at paragraph breaks if that fits, else at line breaks, sentences, words and finally anywhere.

    ``length`` measures a string against ``size``: ``len`` counts characters; pass a token counter to count tokens.
    Overlap is made of whole pieces, so it can be smaller than asked, and is 0 when one piece is bigger than ``overlap``.
    """
    check_options(text, size, overlap)
    if not callable(length) or not all(isinstance(s, str) for s in separators):
        raise TypeError("length must be a function and separators strings")
    pieces = _pieces(text, 0, len(text), size, tuple(separators), length)
    return make_chunks(text, _merge(text, pieces, size, overlap, length), source)
