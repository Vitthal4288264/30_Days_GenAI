# Day 15: Document loader and chunkers (fixed, recursive, heading-aware)

**Course link:** Week 5, Days 2 and 5 (chunking strategies for RAG).

## What I built

A new package, `src/genai30/rag/`, that turns files into chunks a vector store can embed (Day 16). It is standard
library only; reading PDFs needs the optional `pypdf` package (`pip install -e .[pdf]`). No model is called, so nothing
here needs a key and it does not use the Day 1 client.

- `loader.py` (109 lines): `Document` (text, source, metadata), `load_file`, `load_directory`. It reads `.txt .rst .md .markdown .html .htm .pdf`.
- `htmltext.py` (88 lines): `html_to_text` turns a web page into Markdown-like text: headings become `#` lines, lists `- `, `<pre>` a fenced block, table cells `a | b`. Scripts and styles are dropped.
- `core.py` (89 lines): the `Chunk` (text, source, index, start, end, heading), shared argument checks, and `summarize` (chunk sizes, repeated characters, edges that fall inside a word).
- `chunkers.py` (103 lines): `fixed_chunks` and `recursive_chunks`.
- `headings.py` (113 lines): `heading_chunks`, the heading-aware chunker.
- `pipeline.py` (35 lines): `chunk_document` / `chunk_documents` pick a strategy by name; `to_jsonl` / `from_jsonl` write and read chunks for a later store.
- `__main__.py` (79 lines): `python -m genai30.rag`, which compares the strategies on a file or a folder.

Details:

- Every chunk is an exact slice of the document: `text[chunk.start:chunk.end] == chunk.text`. Nothing is re-joined or reworded, and a chunk never starts or ends with whitespace, so a citation can point straight back into the source. Loading uses `\n` for every line ending so the offsets refer to one string.
- **Fixed** windows of N characters (or words) that repeat `overlap` of the previous window. It knows nothing about meaning, so it cuts words and sentences.
- **Recursive** cuts at a paragraph break if that fits, else a line break, a sentence, a word and finally anywhere. The separator stays with the piece before it, and neighbouring pieces are joined up to `size`. Overlap is made of whole pieces, so it can be smaller than asked, and is 0 when a single piece is longer than `overlap`. `length` decides how size is measured: characters by default, or pass a token counter.
- **Heading-aware** treats a heading and what follows it as a section. A section that fits is one chunk; a longer one is cut with the recursive chunker and every piece keeps the heading path (`Guide > Install > Linux`). No chunk crosses a heading, so overlap only happens inside a section. A heading with no body of its own joins the next section, and `min_size` joins short sections up to `size`. `chunk.contextual_text` is the path plus the chunk, for embedding.
- Headings inside fenced code and inside `---` front matter are ignored, so a `# comment` in a code sample does not start a section. Only `#` headings count; underlined (`===`) headings do not.
- A folder load sorts by path, skips hidden files and folders, and records files it could not read (not UTF-8, no text) in a `skipped` list instead of stopping.

Two bugs the tests found while I built it:

- A piece keeps its trailing separator, and I counted that separator against `size`, so `"aaa bbb"` (7 characters) did not fit a size of 7 and was split. Sizes are now measured on the trimmed text, which is what a chunk holds.
- With a large overlap, trimming whitespace could leave a chunk entirely inside its neighbour: a duplicate with nothing new. Such chunks are dropped; no text is lost.

239 new tests, all offline. They cover the HTML conversion, the loader (including a hand-made PDF when `pypdf` is installed), each chunker's exact output, validation, JSONL round trips, the command line, and randomized checks that every chunker keeps its promises (exact slices, size limit, no lost text, overlap limit, nothing crossing a heading). I also broke the code on purpose in 48 places. 45 made a test fail, 4 of them only after I added tests for the gap. The other 3 give the same output as the original on 7,500 random chunkings, so no test can tell them apart.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day15_document_chunking.py
python days/day15_document_chunking/demo.py     # offline: one small guide, three strategies

python -m genai30.rag path/to/notes.md
python -m genai30.rag docs/ --strategy heading --size 800 --min-size 200 --show 3
python -m genai30.rag docs/ --strategy recursive --size 500 --overlap 50 --jsonl chunks.jsonl
```

The demo cuts a 437-character guide with size 170 and overlap 30. This is its table:

```
Strategy   Docs  Chunks  Shortest  Mean  Longest  Overlap  Mid-word edges
---------  ----  ------  --------  ----  -------  -------  --------------
fixed      1     3       156       165   170      59       2
recursive  1     4       67        114   162      21       0
heading    1     5       55        86    162      0        0
```

I did not measure retrieval quality: no embedding model is involved yet. A self-contained snapshot lives in [`Day-15/`](../../Day-15/README.md).

## What I learned

- Fixed windows are the baseline, and the only strategy that cut inside words on this guide: 2 of its 4 inner chunk edges.
- Recursive is not heading-aware. In the demo its first chunk ends with the line `## Install`, and only the overlap carries that heading into the chunk it belongs to. The heading-aware chunker never separates a heading from its text.
- Heading-aware only helps when the text has headings. That is why the HTML conversion keeps them, and why a text with no headings falls back to the recursive chunker.
- Measuring size on the text you actually keep matters: counting a separator that is trimmed away split text that fitted.
- Which strategy retrieves best is a question for Day 18, where recall@k and MRR can compare them on a golden set.
