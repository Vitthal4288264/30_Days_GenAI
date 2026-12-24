# Day 28: Structured outputs: a Pydantic deal scanner with validation and retry

A self-contained snapshot. The deal scanner is a new, independent feature, so only what it runs on is here: the new `deals` package and Day 1's client (the `llm` package, carried forward unchanged, because `ChatClient` and the transports come from it). Needs `pip install pydantic` (or `pip install -e .[structured]` from the repository root); nothing else, and no network or key.

## What was built

- `src/genai30/deals/schema.py`: `Deal` and `DealSelection` as Pydantic models, with `parse_price` (accepts `"$1,299.00"` and `"USD 12"`, refuses `"from $10 to $20"`), refusal of unknown keys, and two checks that read the validation context: each `url` must be in the feed, and a selection may not exceed the limit.
- `src/genai30/deals/structured.py`: `ask_structured`, the retry loop that sends a reply that failed validation back to the model with one line per problem; `extract_json`, `format_errors`, `Parsed`, `StructuredOutputError` and `ScriptedTransport` (replays fixed replies, keeps a copy of every request).
- `src/genai30/deals/scanner.py` and `__main__.py`: `load_feed`, `render_feed`, `scan_deals` and `python -m genai30.deals feed.json`.
- `src/genai30/llm/`: Day 1's client and the Day 3 to 5 token, streaming and arena modules, carried forward unchanged.
- `tests/test_day28_structured_outputs.py`: 116 tests, all offline.

## How to run

```bash
# from the repository root
pytest Day-28               # 116 passed with pydantic installed; the file skips itself without it
python Day-28/demo.py       # what a price may look like, a scripted model that needs three tries, one that never complies
PYTHONPATH=Day-28/src python -m genai30.deals feed.json --provider openai --model YOUR_MODEL --limit 3
```

## What I learned

- The model's JSON Schema and the check come from the same class, so the prompt and the validation cannot drift apart.
- A float with `gt=0` lets infinity through; `allow_inf_nan=False` closes it.
- Validation context (`model_validate_json(text, context=...)`) lets the check know which links were in the feed, so a made-up link is an ordinary validation error the model can be told about.
- Errors come in layers: field errors first, then rules about the whole object, so the demo's model needs three tries.
- A failed call (network, key, server) is not a bad answer and is not retried.
- Not run against a real model, and the price is not checked against the listing's text.

More detail and the limits: [days/day28_structured_outputs/README.md](../days/day28_structured_outputs/README.md)
