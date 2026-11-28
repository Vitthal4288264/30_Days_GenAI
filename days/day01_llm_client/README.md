# Day 1: OpenAI-compatible LLM client

**Course link:** Week 1, Days 1-2 (running a local model with Ollama, the first API call, system vs user prompts, using the OpenAI-style endpoint with many providers).

## What I built

`src/genai30/llm/client.py`, a small chat client that talks to any server exposing `/chat/completions`:

- providers: `openai`, `ollama`, `openrouter`, `gemini` (keys read from `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`)
- model comes from the `model=` argument, or `<PROVIDER>_MODEL` in the environment (Ollama defaults to `llama3.2`)
- `ask(user, system=None)` for the common case, `chat(messages)` for full control
- an injectable transport, so every test runs offline

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day01_llm_client.py

# real call against a local Ollama server (ollama run llama3.2 first)
python days/day01_llm_client/demo.py "Explain tokens in one sentence"
```

## What I learned

- The "system vs user" split is just two entries in the same `messages` list.
- Because the protocol is shared, switching from a cloud model to a local one is a base URL change.
