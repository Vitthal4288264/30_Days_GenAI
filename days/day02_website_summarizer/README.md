# Day 2: Website summarizer

**Course link:** Week 1, Day 1 (the first practical project: take a web page, turn it into a prompt, and ask a model for a summary).

## What I built

`src/genai30/web/summarizer.py`, a standard-library-only pipeline: **HTML -> clean text -> summary prompt -> LLM**.

- `html_to_page(html)` strips scripts, styles, SVG, nav, footer and aside blocks, keeps headings as `#` lines and list items as `- ` lines, decodes entities and collapses whitespace
- `fetch_html(url)` downloads http(s) pages with `urllib`, honours the declared charset, caps the download size, and raises `FetchError` instead of leaking urllib exceptions
- `build_messages(page, max_chars)` builds the system and user messages, truncating long pages on a word boundary
- `summarize_url(url, client)` / `summarize_html(html, client)` run the whole thing with the Day 1 `ChatClient`
- the fetcher and the client transport are injectable, so all 15 tests run offline

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day02_website_summarizer.py

# no arguments: summarises a built-in sample page with a fake model, fully offline
python days/day02_website_summarizer/demo.py

# real page + real model (for example a local Ollama server)
python days/day02_website_summarizer/demo.py https://example.com ollama
```

A self-contained snapshot of this day lives in [`Day-2/`](../../Day-2/README.md).

## What I learned

- A "summarizer" is mostly preparation: most of the quality comes from removing menus, scripts and footers before the model sees the page.
- Page text is untrusted input. The system prompt tells the model to treat it as data, and the `</page>` marker is neutralised so a page cannot close the block and add its own instructions.
- Cutting on a word boundary and saying `[truncated]` keeps the context window under control without confusing the model.
