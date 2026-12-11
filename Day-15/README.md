# Day 15: Document loader and chunkers (fixed, recursive, heading-aware)

A self-contained snapshot. This is a new feature that does not extend Day 14's `codegen` code, so nothing is carried forward from Day 14. It makes no model calls, so it does not borrow the Day 1 client either: the folder holds only Day 15's own files and the package marker `genai30/__init__.py`. Nothing here needs `pip install`.

## What was built

- `src/genai30/rag/loader.py` (109 lines): `Document`, `load_file`, `load_directory` for `.txt .rst .md .markdown .html .htm .pdf` (PDF needs the optional `pypdf`)
- `src/genai30/rag/htmltext.py` (88 lines): `html_to_text`, a web page to Markdown-like text that keeps its headings
- `src/genai30/rag/core.py` (89 lines): the `Chunk`, shared checks and `summarize`
- `src/genai30/rag/chunkers.py` (103 lines): `fixed_chunks` and `recursive_chunks`
- `src/genai30/rag/headings.py` (113 lines): `heading_chunks`, which keeps the heading path and never crosses a heading
- `src/genai30/rag/pipeline.py` (35 lines): pick a strategy by name; chunks to and from JSON lines
- `src/genai30/rag/__main__.py` (79 lines): `python -m genai30.rag`
- `tests/test_day15_document_chunking.py`: 239 tests

## How to run

```bash
# from the repository root
pytest Day-15            # 239 tests, all offline (three need pypdf and skip without it)

python Day-15/demo.py    # one small guide cut three ways
cd Day-15/src && python -m genai30.rag ../../README.md --size 400 --overlap 40     # compare the strategies
```

## What I learned

- Make a chunk an exact slice of the document (`text[start:end] == chunk.text`): citations and debugging both get easy.
- Measure size on the text you keep. A trailing separator that is trimmed away should not count.
- A chunker that does not know about headings can strand a heading at the end of a chunk; the heading-aware one cannot.

More detail: [days/day15_document_chunking/README.md](../days/day15_document_chunking/README.md)
