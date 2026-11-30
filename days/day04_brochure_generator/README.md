# Day 4: Two-step brochure generator with streaming

**Course link:** Week 1, Day 5 (chaining model calls, asking for JSON, streaming replies).

## What I built

Two small modules, standard library only. Together they turn a company's landing page into a brochure in two model calls.

**`src/genai30/web/brochure.py`: the two-step pipeline**

1. `extract_links(html, base_url)` collects the page's links: absolute, no fragments, no duplicates, same site only.
2. **Step 1, the link picker.** `pick_links(...)` asks the model for JSON (`{"links": [{"type": ..., "url": ...}]}`). `parse_link_choice(...)` reads the reply even when it is wrapped in prose or a code fence, and keeps only URLs that were really on the page, so an invented or injected URL is never fetched.
3. **Step 2, the brochure.** The chosen pages are fetched, labelled and sent in one prompt, and `stream_brochure(...)` yields the brochure text piece by piece. `make_brochure(...)` returns it as one string.
4. If step 1 returns unusable JSON, the brochure is built from the landing page alone. A chosen link that fails to download is skipped. Both are reported through an optional `log` callback.

**`src/genai30/llm/stream.py`: streaming for the Day 1 client**

- `StreamingClient` is a `ChatClient` with an extra `.stream(messages)` that yields text as it is generated (`.chat` and `.ask` still work).
- `iter_sse_text(lines)` parses server-sent events (`data: {...}` lines, ended by `data: [DONE]`).
- `http_stream_transport` is the real `urllib` transport; `fake_stream_transport(chunks)` is the offline one for tests and demos.

The streaming client sits in its own file (96 lines) so later days, such as the Gradio chat on Day 6, can reuse it. `brochure.py` is 142 lines.

39 new tests, all offline: SSE parsing edge cases, true incremental streaming, the `urllib` transport (with `urlopen` patched), link extraction, JSON parsing and validation, and the whole pipeline with fake fetcher and fake model.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day04_brochure_generator.py

# offline demo: sample site, scripted fake model (steps on stderr, brochure streams to stdout)
python days/day04_brochure_generator/demo.py

# a real site with a local Ollama server, or another provider with its key in the environment
python days/day04_brochure_generator/demo.py https://example.com
python days/day04_brochure_generator/demo.py https://example.com openai   # needs OPENAI_API_KEY and OPENAI_MODEL
```

In code:

```python
from genai30.llm import StreamingClient
from genai30.web import stream_brochure

client = StreamingClient("ollama")
for piece in stream_brochure("https://example.com", client, log=print):
    print(piece, end="", flush=True)
```

To see what a brochure prompt will cost before sending it, pass `build_brochure_messages(...)` to the Day 3 `estimate_call`.

A self-contained snapshot of this day lives in [`Day-4/`](../../Day-4/README.md).

## What I learned

- The output of step 1 is only a suggestion. Code has to check it before acting on it: here every chosen URL must be one the page really links to, on the same site, because page text (and so the model's choice) can be steered by whoever wrote the page.
- Chat models rarely return bare JSON. Take the outermost `{...}`, check the shape, and decide up front what happens when it is wrong (here: fall back to the landing page).
- A streamed reply is a series of small events, not one body. The first event often carries only the role, the last only a finish reason, and some servers add a usage event with an empty `choices` list. A parser has to ignore all of those.
- A generator makes the pipeline lazy: the fetching and step 1 run when the first piece is requested, and a connection error can arrive after part of the text is already on screen.
- Step 2's prompt grows with `max_links * max_chars`, so those two numbers are the cost knobs.
