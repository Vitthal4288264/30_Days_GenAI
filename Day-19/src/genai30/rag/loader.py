"""Day 15: load documents from disk.

A ``Document`` is text plus where it came from. HTML is turned into Markdown-like text by ``htmltext``.
Loading uses ``\\n`` for every line ending, so the character offsets that chunks record later (``start`` and
``end``) all refer to this one string. Standard library only. PDF needs the optional ``pypdf`` package,
which is imported only when a PDF is read.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .htmltext import html_to_text

FORMATS = {".txt": "text", ".rst": "text", ".md": "markdown", ".markdown": "markdown",
           ".html": "html", ".htm": "html", ".pdf": "pdf"}
BOM = chr(0xFEFF)  # a byte order mark; built with chr() so no invisible character sits in this file


class LoaderError(Exception):
    """One file could not become a Document. ``path`` and ``reason`` say which and why."""

    def __init__(self, path, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path, self.reason = str(path), reason


@dataclass(frozen=True)
class Document:
    text: str
    source: str  # a relative path for a folder load, the path as given for a single file
    metadata: dict = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a non-empty string")


def normalize(text: str) -> str:
    """Use ``\\n`` for every line ending; drop a leading byte order mark and NUL characters."""
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").lstrip(BOM)


def _read_pdf(path: Path) -> tuple[str, dict]:
    try:
        from pypdf import PdfReader  # optional: pip install pypdf
    except ImportError as err:
        raise LoaderError(path, "reading PDF files needs the optional pypdf package (pip install pypdf)") from err
    try:
        pages = [(page.extract_text() or "").strip() for page in PdfReader(str(path)).pages]
    except Exception as err:  # pypdf raises many kinds of error for a damaged file
        raise LoaderError(path, f"cannot read PDF ({err})") from err
    return normalize("\n\n".join(page for page in pages if page)), {"format": "pdf", "pages": len(pages)}


def load_file(path, source: str | None = None) -> Document:
    """Read one file. The type comes from the extension; text must be UTF-8."""
    path = Path(path)
    kind = FORMATS.get(path.suffix.lower())
    if kind is None:
        raise LoaderError(path, f"unsupported file type '{path.suffix or '(none)'}' (supported: {', '.join(sorted(FORMATS))})")
    if kind == "pdf":
        text, metadata = _read_pdf(path)
    else:
        try:
            text = normalize(path.read_bytes().decode("utf-8-sig"))
        except OSError as err:
            raise LoaderError(path, f"cannot read ({err.strerror or err})") from err
        except UnicodeDecodeError as err:
            raise LoaderError(path, f"not UTF-8 text ({err.reason} at byte {err.start})") from err
        metadata = {"format": kind}
        if kind == "html":
            text, title = html_to_text(text)
            metadata["title"] = title
    return Document(text, source or str(path), metadata)


def load_directory(root, suffixes: Iterable[str] | None = None, skipped: list | None = None) -> list[Document]:
    """Load every supported file under ``root``, sorted by path. Hidden files and folders are ignored.

    A file that cannot be read, or has no text, is left out; ``(source, reason)`` is added to ``skipped``
    when a list is given, so a bad file never stops the rest.
    """
    root = Path(root)
    if not root.is_dir():
        raise LoaderError(root, "not a folder")
    wanted = {s.lower() if s.startswith(".") else "." + s.lower() for s in suffixes} if suffixes else set(FORMATS)
    found = []
    for folder, names, files in os.walk(root):
        names[:] = [n for n in names if not n.startswith(".")]  # do not enter hidden folders
        found += [Path(folder, f) for f in files if not f.startswith(".") and Path(f).suffix.lower() in wanted]
    documents = []
    for path in sorted(found, key=lambda p: p.relative_to(root).as_posix()):
        source = path.relative_to(root).as_posix()
        try:
            document = load_file(path, source)
        except LoaderError as err:
            if skipped is not None:
                skipped.append((source, err.reason))
            continue
        if document.text.strip():
            documents.append(document)
        elif skipped is not None:
            skipped.append((source, "no text"))
    return documents
