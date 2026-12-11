"""Document chunking, offline. Usage: python demo.py

One small guide is cut three ways so the differences are visible: where each chunk starts and stops,
which heading it belongs to, and what a heading-aware chunk would be embedded as.
To try your own files: python -m genai30.rag <file or folder> --size 300 --overlap 40
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.rag import (Document, chunk_document, heading_chunks, html_to_text, summarize)
from genai30.rag.__main__ import format_table

GUIDE = """# Pocket Guide

A short guide used to compare chunkers.

## Install

Install the package with pip. Then check the version. Installing inside a virtual environment keeps your system clean and makes it easy to start over.

```bash
# create the environment
python -m venv .venv
```

## Use

Call `run()` with a file name. It prints one line per chunk.

### Options

Use `--size` for the largest chunk and `--overlap` for the repeated part.
"""

PAGE = """<html><head><title>Pocket Guide</title><style>p { color: red }</style></head><body>
<h1>Pocket Guide</h1><p>A short guide, as a web page.</p>
<h2>Install</h2><p>Run <code>pip install pocket</code>.</p>
<ul><li>Python 3.10 or newer</li><li>No other packages</li></ul>
<h2>Use</h2><pre>
pocket run notes.md
</pre></body></html>"""


def show(name, chunks, text):
    print(f"-- {name}: {len(chunks)} chunks")
    for c in chunks:
        cut_in = "~" if c.start > 0 and text[c.start - 1].isalnum() and text[c.start].isalnum() else " "
        cut_out = "~" if c.end < len(text) and text[c.end - 1].isalnum() and text[c.end].isalnum() else " "
        label = f"[{c.heading}]" if c.heading else ""
        first = c.text.splitlines()[0][:44]
        print(f"   {c.index} {c.start:>3}:{c.end:<3} {cut_in}{cut_out} {label:30} {first!r}")
    print("   (~ marks an edge that falls inside a word)\n")


def main() -> int:
    print("== 1. HTML becomes Markdown-like text, so headings survive ==")
    text, title = html_to_text(PAGE)
    print(f"title: {title!r}\n{text}\n")

    print("== 2. One guide, three strategies (size 170, overlap 30) ==")
    document = Document(GUIDE, "guide.md")
    options = {"size": 170, "overlap": 30}
    results = {name: chunk_document(document, name, **options) for name in ("fixed", "recursive", "heading")}
    for name, chunks in results.items():
        show(name, chunks, GUIDE)

    print("== 3. The numbers ==")
    rows = []
    for name, chunks in results.items():
        s = summarize(chunks, {"guide.md": GUIDE})
        rows.append((name, 1, s.count, s.shortest, f"{s.mean:.0f}", s.longest, s.overlap_chars, s.mid_word_edges))
    print(format_table(rows), end="\n\n")

    print("== 4. What a heading-aware chunk is embedded as ==")
    chunk = [c for c in results["heading"] if c.heading == "Pocket Guide > Use > Options"][0]
    print(chunk.contextual_text, end="\n\n")

    print("== 5. A heading-aware chunker on the converted page ==")
    for c in heading_chunks(text, size=80, overlap=0, min_size=25):
        print(f"   [{c.heading or '(none)'}] {c.text!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
