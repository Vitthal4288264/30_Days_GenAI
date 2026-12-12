"""Day 16: turn chunks into vectors, search them by cosine similarity and keep them in one JSON file.

An ``Embedder`` is a name plus a function ``texts -> vectors``. ``hash_embedder`` works offline;
``api_embedder`` calls an OpenAI-compatible ``/embeddings`` endpoint. The store keeps unit-length vectors,
so cosine similarity is a dot product. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from ..llm.client import PROVIDERS, LLMError, Transport, http_transport
from .core import Chunk


@dataclass(frozen=True)
class Embedder:
    name: str  # saved with the store: vectors from two different embedders must never be compared
    embed: Callable[[list[str]], Sequence[Sequence[float]]]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, -1 to 1


def hash_embedder(dim: int = 256) -> Embedder:
    """Offline stand-in: each word adds 1 to a bucket picked by its hash. It matches shared words, not meaning."""
    if dim < 1:
        raise ValueError("dim must be at least 1")

    def embed(texts: list[str]) -> list[list[float]]:
        vectors = [[0.0] * dim for _ in texts]
        for vector, text in zip(vectors, texts):
            for word in re.findall(r"\w+", text.casefold()):
                # not hash(): Python salts it per process, so a saved store would stop matching new queries
                vector[int.from_bytes(hashlib.sha256(word.encode()).digest()[:8], "big") % dim] += 1.0
        return vectors

    return Embedder(f"hash-{dim}", embed)


def api_embedder(provider: str = "ollama", model: str | None = None, api_key: str | None = None,
                 transport: Transport | None = None, batch_size: int = 64) -> Embedder:
    """Real embeddings. The model comes from ``model`` or ``<PROVIDER>_EMBED_MODEL``."""
    if provider not in PROVIDERS:
        raise LLMError(f"unknown provider '{provider}', choose from {sorted(PROVIDERS)}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    spec = PROVIDERS[provider]
    model = model or os.environ.get(f"{provider.upper()}_EMBED_MODEL")
    if not model:
        raise LLMError(f"no embedding model for '{provider}': pass model= or set {provider.upper()}_EMBED_MODEL")
    api_key = api_key or (os.environ.get(spec.api_key_env) if spec.api_key_env else None)
    if spec.api_key_env and not api_key and transport is None:
        raise LLMError(f"missing API key: set {spec.api_key_env}")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def embed(texts: list[str]) -> list[list[float]]:
        vectors: list = []
        for first in range(0, len(texts), batch_size):
            batch = texts[first:first + batch_size]
            data = (transport or http_transport)(f"{spec.base_url}/embeddings", headers, {"model": model, "input": batch})
            try:  # rows carry their input position; a server that leaves it out answers in order
                rows = {row.get("index", i): row["embedding"] for i, row in enumerate(data["data"])}
                if len(data["data"]) != len(batch) or set(rows) != set(range(len(batch))):
                    raise LLMError(f"expected embeddings 0 to {len(batch) - 1}, got {len(data['data'])} rows")
            except (KeyError, TypeError, AttributeError) as err:
                raise LLMError(f"unexpected response shape: {str(data)[:200]}") from err
            vectors += [rows[i] for i in range(len(batch))]
        return vectors

    return Embedder(f"{provider}:{model}", embed)


def unit(vector: Sequence[float]) -> list[float]:
    """Scale to length 1. An all-zero vector stays zero, so it scores 0 against everything."""
    values = [float(x) for x in vector]
    norm = math.hypot(*values)
    if not math.isfinite(norm):
        raise ValueError("a vector holds NaN or infinity")
    return [x / norm for x in values] if norm else values


def _same_length(vectors: Iterable[list[float]]) -> None:
    lengths = sorted({len(v) for v in vectors})
    if len(lengths) > 1 or 0 in lengths:
        raise ValueError(f"vectors must all have one length above 0, got {lengths}")


class VectorStore:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._rows: dict[str, tuple[Chunk, list[float]]] = {}  # chunk id -> chunk and unit vector

    def __len__(self) -> int:
        return len(self._rows)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.embedder.embed(texts)
        if len(vectors) != len(texts):
            raise ValueError(f"the embedder returned {len(vectors)} vectors for {len(texts)} texts")
        return [unit(v) for v in vectors]

    def index(self, chunks: Iterable[Chunk]) -> int:
        """Embed and store chunks. Every source in this call replaces all that was stored for it.

        So pass all of a document's chunks at once. If anything fails, the store is left as it was.
        """
        chunks = list(chunks)
        if len({c.id for c in chunks}) != len(chunks):
            raise ValueError("two chunks share an id (same source and index)")
        if not chunks:
            return 0
        vectors = self._embed([c.contextual_text for c in chunks])
        sources = {c.source for c in chunks}
        rows = {key: row for key, row in self._rows.items() if row[0].source not in sources}
        rows.update((c.id, (c, v)) for c, v in zip(chunks, vectors))
        _same_length(v for _, v in rows.values())
        self._rows = rows
        return len(chunks)

    def remove(self, source: str) -> int:
        """Forget a document; returns how many chunks went."""
        ids = [key for key, (chunk, _) in self._rows.items() if chunk.source == source]
        for key in ids:
            del self._rows[key]
        return len(ids)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        """The ``k`` most similar chunks, best first; ties go by source and position."""
        if k < 1:
            raise ValueError("k must be at least 1")
        if not self._rows:
            return []
        [wanted] = self._embed([query])
        _same_length([wanted, next(iter(self._rows.values()))[1]])  # zip would silently drop the extra numbers
        hits = [Hit(chunk, sum(a * b for a, b in zip(wanted, v))) for chunk, v in self._rows.values()]
        return sorted(hits, key=lambda h: (-h.score, h.chunk.source, h.chunk.index))[:k]

    def save(self, path: str | Path) -> None:
        """Write one JSON file, via a temporary file so that a failed write keeps the old one."""
        path = Path(path)
        rows = [{**chunk.to_dict(), "vector": vector} for chunk, vector in self._rows.values()]
        temp = path.with_name(path.name + ".tmp")
        try:
            temp.write_text(json.dumps({"embedder": self.embedder.name, "rows": rows}, ensure_ascii=False), "utf-8")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder) -> "VectorStore":
        """Read a saved store. ``embedder`` must be the one that built it."""
        text = Path(path).read_text(encoding="utf-8")
        try:
            data = json.loads(text)
            name = data["embedder"]
            rows = [(Chunk.from_dict(row), [float(x) for x in row["vector"]]) for row in data["rows"]]
        except (ValueError, KeyError, TypeError) as err:
            raise ValueError(f"{path} is not a vector store file: {err!r}") from err
        if name != embedder.name:
            raise ValueError(f"{path} was built with '{name}', not '{embedder.name}': index the documents again")
        _same_length(v for _, v in rows)
        store = cls(embedder)
        store._rows = {chunk.id: (chunk, v) for chunk, v in rows}
        return store
