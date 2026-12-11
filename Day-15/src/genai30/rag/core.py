"""Day 15: what every chunker shares: the ``Chunk``, argument checks, span trimming and statistics.

Every chunk is an exact slice of the text, never trimmed or re-joined: ``text[chunk.start:chunk.end] == chunk.text``.
That keeps a citation able to point back into the source. Chunks never start or end with whitespace.
Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    index: int  # position within its document, from 0
    start: int  # offsets into the document text
    end: int
    heading: str = ""  # "Guide > Install" for a heading-aware chunk, else ""

    @property
    def id(self) -> str:
        return f"{self.source}#{self.index}"

    @property
    def contextual_text(self) -> str:
        """What to embed when the section title matters: the heading path, a blank line, then the chunk."""
        return f"{self.heading}\n\n{self.text}" if self.heading else self.text

    def to_dict(self) -> dict:
        return {"id": self.id, "source": self.source, "index": self.index, "start": self.start,
                "end": self.end, "heading": self.heading, "text": self.text}

    @classmethod
    def from_dict(cls, data: Mapping) -> "Chunk":
        return cls(data["text"], data["source"], data["index"], data["start"], data["end"], data.get("heading", ""))


def check_options(text, size, overlap) -> None:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(f"size must be a whole number of at least 1, got {size!r}")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or not 0 <= overlap < size:
        raise ValueError(f"overlap must be a whole number from 0 to size - 1 ({size - 1}), got {overlap!r}")


def make_chunks(text: str, spans: Sequence[tuple[int, int]], source: str = "",
                headings: Sequence[str] | None = None) -> list[Chunk]:
    """Trim each span's whitespace, drop empty ones and number the rest. ``headings`` lines up with ``spans``.

    A span that trimming leaves inside its neighbour (all overlap, nothing new) is dropped; no text is lost.
    """
    kept = []  # (start, end, heading)
    for number, (start, end) in enumerate(spans):
        piece = text[start:end]
        start, end = start + len(piece) - len(piece.lstrip()), end - (len(piece) - len(piece.rstrip()))
        if start >= end or (kept and start >= kept[-1][0] and end <= kept[-1][1]):
            continue
        while kept and kept[-1][0] >= start and kept[-1][1] <= end:
            kept.pop()
        kept.append((start, end, headings[number] if headings else ""))
    return [Chunk(text[s:e], source, number, s, e, heading) for number, (s, e, heading) in enumerate(kept)]


@dataclass(frozen=True)
class ChunkStats:
    count: int
    shortest: int
    longest: int
    mean: float
    overlap_chars: int  # characters that appear in two neighbouring chunks
    mid_word_edges: int  # chunk edges that fall inside a word


def summarize(chunks: Sequence[Chunk], texts: Mapping[str, str]) -> ChunkStats:
    """Describe a chunking. ``texts`` maps each chunk's ``source`` to the text it was cut from."""
    if not chunks:
        return ChunkStats(0, 0, 0, 0.0, 0, 0)
    sizes = [len(c.text) for c in chunks]
    overlap = sum(max(0, a.end - b.start) for a, b in zip(chunks, chunks[1:]) if a.source == b.source)
    inside = 0
    for c in chunks:
        text = texts[c.source]
        inside += c.start > 0 and text[c.start - 1].isalnum() and text[c.start].isalnum()
        inside += c.end < len(text) and text[c.end - 1].isalnum() and text[c.end].isalnum()
    return ChunkStats(len(chunks), min(sizes), max(sizes), sum(sizes) / len(sizes), overlap, inside)
