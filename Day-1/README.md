# Day 1: OpenAI-compatible LLM client

A self-contained snapshot of the repo as it stood at the end of Day 1. Nothing here needs `pip install`.

## What was built

`src/genai30/llm/client.py`, a small chat client for any server that exposes `/chat/completions` (OpenAI, Ollama, OpenRouter, Gemini's OpenAI-compatible endpoint):

- `ask(user, system=None)` for the common case, `chat(messages)` for full control
- the model comes from `model=` or `<PROVIDER>_MODEL` (Ollama defaults to `llama3.2`); keys come from environment variables
- an injectable transport and `fake_transport(reply)` keep every test offline

## How to run

```bash
# from the repository root
pytest Day-1

# or from inside this folder
cd Day-1 && pytest

# demo: falls back to a fake model if no Ollama server is running
python Day-1/demo.py "Explain tokens in one sentence"
```

## What I learned

- The "system vs user" split is just two entries in the same `messages` list.
- Because the protocol is shared, switching from a cloud model to a local one is a base URL change.

More detail: [days/day01_llm_client/README.md](../days/day01_llm_client/README.md)
