# Day 2: Website summarizer

A self-contained snapshot: the Day 1 client (carried forward unchanged) plus the Day 2 summarizer. Nothing here needs `pip install`.

## What was built

`src/genai30/web/summarizer.py`, a standard-library-only pipeline: **HTML -> clean text -> summary prompt -> LLM**.

- `html_to_page(html)` drops scripts, styles, SVG, nav, footer and aside, keeps headings as `#` lines and list items as `- ` lines, decodes entities and collapses whitespace
- `fetch_html(url)` downloads http(s) pages with `urllib`, honours the declared charset and raises `FetchError` on failure
- `build_messages(page, max_chars)` builds the system and user prompts and truncates long pages on a word boundary
- `summarize_url(url, client)` / `summarize_html(html, client)` run the whole pipeline with the Day 1 `ChatClient`

## How to run

```bash
# from the repository root
pytest Day-2          # 21 tests: 6 from Day 1, 15 new, all offline

# demo with no arguments: built-in sample page and a fake model
python Day-2/demo.py

# real page and a real model (for example a local Ollama server)
python Day-2/demo.py https://example.com ollama
```

## What I learned

- Most of a summarizer's quality comes from cleaning the page before the model sees it.
- Page text is untrusted input: the system prompt says to treat it as data, and a `</page>` inside the page is neutralised so it cannot end the block early.
- Truncating on a word boundary and marking `[truncated]` keeps the prompt inside the context window.

More detail: [days/day02_website_summarizer/README.md](../days/day02_website_summarizer/README.md)
