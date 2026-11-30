# Day 4: Two-step brochure generator with streaming

A self-contained snapshot: the Day 1 client, the Day 2 summarizer and the Day 3 token estimator carried forward (only the two package `__init__.py` files changed, to export the new names), plus the Day 4 streaming client and brochure generator. Nothing here needs `pip install`.

## What was built

- `src/genai30/llm/stream.py`: `StreamingClient` (a `ChatClient` with `.stream(messages)`), `iter_sse_text` (server-sent-events parser), `http_stream_transport` and the offline `fake_stream_transport`
- `src/genai30/web/brochure.py`: `extract_links` -> **step 1** model picks links as JSON (`pick_links`, `parse_link_choice`, which keeps only URLs really on the page) -> fetch them -> **step 2** `stream_brochure` yields the brochure as it is generated; `make_brochure` returns it as one string
- fallbacks: unusable JSON means the landing page alone is used, a failing link is skipped, both reported via an optional `log` callback

## How to run

```bash
# from the repository root
pytest Day-4          # 88 tests: 6 from Day 1, 15 from Day 2, 28 from Day 3, 39 new, all offline

# offline demo: built-in sample site and a scripted fake model; the brochure streams to the terminal
python Day-4/demo.py

# a real site with local Ollama, or name another provider (needs its API key and <PROVIDER>_MODEL set)
python Day-4/demo.py https://example.com
python Day-4/demo.py https://example.com openai
```

## What I learned

- A model's step-1 answer is a suggestion; check it before acting. Chosen URLs must be real, same-site links from the page.
- Chat models wrap JSON in prose or code fences, so parse the outermost `{...}`, validate it and plan the fallback.
- A stream is many small events (role-only first, finish reason last, sometimes a usage event with no choices); the parser must ignore those.
- Generators make the pipeline lazy: errors in steps 1 and 2 show up when you start iterating, and a connection error can come after partial output.

More detail: [days/day04_brochure_generator/README.md](../days/day04_brochure_generator/README.md)
