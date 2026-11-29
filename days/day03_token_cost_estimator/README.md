# Day 3: Token counter and cost estimator

**Course link:** Week 1, Day 4 (tokens, tokenizers, context windows and what API calls cost).

## What I built

`src/genai30/llm/tokens.py`, standard library only. It answers three questions before you spend money on a call:
**how many tokens is this, will it fit in the context window, and what will it cost?**

- `heuristic_tokens(text)` is a dependency-free estimate (about 5 letters per token, one token per symbol, digit group of three, or newline run). It is a rough guide, not calibrated against a real tokenizer.
- `tiktoken_counter()` gives exact OpenAI-style counts through the optional `tiktoken` package, imported lazily (`pip install -e .[tokens]`).
- `count_messages(messages)` counts a whole chat request including the per-message framing overhead.
- `ModelSpec(context_window, input_per_mtok, output_per_mtok)` describes a model; `load_specs(json_text)` reads a JSON file of them. No model names or prices are hard-coded, because both change constantly.
- `estimate_call(messages, spec, max_output_tokens)` returns an `Estimate` with input/output tokens, cost, `headroom` and `fits`. It is a worst case: the whole input plus a full-length reply.
- `trim_history(messages, max_input_tokens)` keeps the system prompt and as many of the newest messages as fit.
- it works directly on the prompts the Day 2 summarizer builds, so you can see what a page will cost before calling a model

28 tests, all offline (the `tiktoken` adapter is tested with a fake module).

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day03_token_cost_estimator.py

# offline demo: cost of summarising a sample page on three example specs, then trimming a long chat
python days/day03_token_cost_estimator/demo.py

# a real page and your own specs file
python days/day03_token_cost_estimator/demo.py https://example.com my_specs.json
```

A `specs.json` looks like `{"my-model": {"context_window": 8192, "input_per_mtok": 0.15, "output_per_mtok": 0.6}}`.
The prices in the built-in demo are made-up numbers for illustration.

A self-contained snapshot of this day lives in [`Day-3/`](../../Day-3/README.md).

## What I learned

- The context window has to hold the prompt **and** the reply, so the useful check is `input + max_output <= window`, not just the input size.
- Output tokens usually cost several times more than input tokens, so capping `max_output_tokens` is the cheapest lever on a bill.
- Tokens are not words: symbols, code, digits and non-English text all cost more than plain English prose, and a heuristic can only be a ballpark. Use a real tokenizer when exact numbers matter.
- Chat requests carry framing overhead per message, so counting only the message text under-counts.
- Prices and window sizes go stale, so they belong in data you pass in, not in code.
- When trimming a conversation, stop at the first message that does not fit; skipping over it would leave a history with holes.
