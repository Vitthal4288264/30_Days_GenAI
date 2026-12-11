"""Day 15: heading-aware chunking for Markdown (and the Markdown-like text that ``html_to_text`` makes).

A section is a heading and everything up to the next heading. A section that fits becomes one chunk. A longer one
is cut with ``recursive_chunks``, and the pieces keep its heading path ("Guide > Install > Linux"). No chunk ever
crosses a heading, so overlap only happens inside a section. Only ``#`` style headings count; ``#`` lines inside
fenced code and inside YAML front matter are ignored. Standard library only.
"""

from __future__ import annotations

import re
from typing import Callable, Iterator, Sequence

from .chunkers import DEFAULT_SEPARATORS, recursive_chunks
from .core import Chunk, check_options, make_chunks

HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(\S.*?)(?:[ \t]+#+)?\s*$")  # "## Title ##" gives Title; "# C#" gives C#
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
SEPARATOR = " > "


def _front_matter_lines(lines: list[str]) -> int:
    """How many lines of ``---`` front matter open the text (0 when there is none or it never closes)."""
    if lines and lines[0].rstrip() == "---":
        for number, line in enumerate(lines[1:], start=1):
            if line.rstrip() in ("---", "..."):
                return number + 1
    return 0


def find_headings(text: str) -> Iterator[tuple[int, int, str]]:
    """Yield ``(offset, level, title)`` for each heading line, skipping fenced code and front matter."""
    lines = text.split("\n")
    skip, offset, fence = _front_matter_lines(lines), 0, None
    for number, line in enumerate(lines):
        here, offset = offset, offset + len(line) + 1
        if number < skip:
            continue
        opening = FENCE.match(line)
        if fence:
            closing = line.strip()
            if closing and set(closing) == {fence[0]} and len(closing) >= fence[1]:
                fence = None
        elif opening:
            fence = (opening.group(1)[0], len(opening.group(1)))
        elif (heading := HEADING.match(line)):
            yield here, len(heading.group(1)), heading.group(2).strip()


def _sections(text: str) -> list[list]:
    """``[start, end, path]`` for each section, in order. A heading with no body of its own joins the next section."""
    marks = list(find_headings(text))
    bounds = [m[0] for m in marks] + [len(text)]
    found, stack = [], []  # stack: the open (level, title) pairs
    if not marks or (bounds[0] > 0 and text[:bounds[0]].strip()):
        found.append([0, bounds[0] if marks else len(text), (), False])
    for number, (offset, level, title) in enumerate(marks):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        newline = text.find("\n", offset)
        has_body = newline >= 0 and bool(text[newline:bounds[number + 1]].strip())
        found.append([offset, bounds[number + 1], tuple(t for _, t in stack), not has_body])
    sections, carried = [], None
    for number, (start, end, path, empty) in enumerate(found):
        start, carried = (start if carried is None else carried), None
        if empty and number < len(found) - 1:
            carried = start
        else:
            sections.append([start, end, path])
    return sections


def _common(a: Sequence[str], b: Sequence[str]) -> tuple[str, ...]:
    shared = []
    for x, y in zip(a, b):
        if x != y:
            break
        shared.append(x)
    return tuple(shared)


def heading_chunks(text: str, size: int = 500, overlap: int = 50, min_size: int = 0,
                   separators: Sequence[str] = DEFAULT_SEPARATORS, length: Callable[[str], int] = len,
                   source: str = "") -> list[Chunk]:
    """One chunk per section, or several when a section is longer than ``size``.

    ``min_size`` joins a section shorter than that to the section after it, when the two fit in ``size``; the
    chunk's heading is then the part of the two paths they share. Text before the first heading has heading "".
    """
    check_options(text, size, overlap)
    if isinstance(min_size, bool) or not isinstance(min_size, int) or min_size < 0:
        raise ValueError(f"min_size must be a whole number of 0 or more, got {min_size!r}")
    sections = _sections(text)
    if min_size:
        joined = [sections[0]] if sections else []
        for start, end, path in sections[1:]:
            last = joined[-1]
            if length(text[last[0]:last[1]].strip()) < min_size and length(text[last[0]:end].strip()) <= size:
                last[1], last[2] = end, _common(last[2], path)
            else:
                joined.append([start, end, path])
        sections = joined
    spans, headings = [], []
    for start, end, path in sections:
        if length(text[start:end].strip()) <= size:
            parts = [(start, end)]
        else:
            parts = [(start + c.start, start + c.end)
                     for c in recursive_chunks(text[start:end], size, overlap, separators, length)]
        spans += parts
        headings += [SEPARATOR.join(path)] * len(parts)
    return make_chunks(text, spans, source, headings)
