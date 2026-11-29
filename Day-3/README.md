# Day 3: Token counter and cost estimator

A self-contained snapshot: the Day 1 client and the Day 2 summarizer (carried forward unchanged) plus the Day 3 token and cost estimator. Nothing here needs `pip install`.

## What was built

`src/genai30/llm/tokens.py`, standard library only: **count tokens, check the context window, estimate the cost.**

- `heuristic_tokens(text)` is a dependency-free estimate, a rough guide not calibrated against a real tokenizer
- `tiktoken_counter()` gives exact OpenAI-style counts through the optional `tiktoken` package (lazy import)
- `count_messages(messages)` counts a chat request including per-message framing overhead
- `ModelSpec` and `load_specs(json_text)` describe models without hard-coding names or prices
- `estimate_call(messages, spec, max_output_tokens)` returns an `Estimate` (tokens, cost, `headroom`, `fits`)
- `trim_history(messages, max_input_tokens)` keeps the system prompt and the newest messages that fit

## How to run

```bash
# from the repository root
pytest Day-3          # 49 tests: 6 from Day 1, 15 from Day 2, 28 new, all offline

# demo with no arguments: built-in sample page, made-up example prices, a long chat trimmed to fit
python Day-3/demo.py

# a real page and your own specs file
python Day-3/demo.py https://example.com my_specs.json
```

## What I learned

- The window must hold the prompt and the reply, so check `input + max_output <= window`.
- Output tokens are the expensive ones; capping `max_output_tokens` is the cheapest cost control.
- A word-based guess is only a ballpark: code, symbols, digits and non-English text cost more tokens than plain prose.
- Prices and window sizes go stale, so pass them in as data instead of hard-coding them.

More detail: [days/day03_token_cost_estimator/README.md](../days/day03_token_cost_estimator/README.md)
