"""Day 15: one entry point for the three chunkers, and a JSONL form that a later embedding store can read."""

from __future__ import annotations

import json
from typing import Iterable

from .chunkers import fixed_chunks, recursive_chunks
from .core import Chunk
from .headings import heading_chunks
from .loader import Document

STRATEGIES = {"fixed": fixed_chunks, "recursive": recursive_chunks, "heading": heading_chunks}


def chunk_document(document: Document, strategy: str = "recursive", **options) -> list[Chunk]:
    """Chunk one document. ``options`` go to the strategy (``size``, ``overlap``, and its own such as ``unit``)."""
    try:
        chunker = STRATEGIES[strategy]
    except KeyError:
        raise ValueError(f"unknown strategy '{strategy}' (choose from: {', '.join(STRATEGIES)})") from None
    return chunker(document.text, source=document.source, **options)


def chunk_documents(documents: Iterable[Document], strategy: str = "recursive", **options) -> list[Chunk]:
    return [chunk for document in documents for chunk in chunk_document(document, strategy, **options)]


def to_jsonl(chunks: Iterable[Chunk]) -> str:
    """One JSON object per line, ending with a newline (empty text for no chunks)."""
    return "".join(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n" for chunk in chunks)


def from_jsonl(text: str) -> list[Chunk]:
    return [Chunk.from_dict(json.loads(line)) for line in text.splitlines() if line.strip()]
