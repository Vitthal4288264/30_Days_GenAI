# Day 7: Tool registry and dispatch loop

A self-contained snapshot: everything from Day 6 (the client, summarizer, token estimator, streaming client, brochure generator, arena and chat UI) carried forward unchanged, plus the new `genai30/tools` package. It builds on the Day 1 client. Nothing here needs `pip install`.

## What was built

- `src/genai30/tools/schema.py` (72 lines, standard library only)
  - `type_schema`, `function_schema`: a typed function and its Google-style docstring become a JSON schema
  - `check_value`: checks the model's arguments against that schema
- `src/genai30/tools/registry.py` (157 lines, standard library only)
  - `ToolRegistry`: register functions, list their schemas, `execute(name, arguments)` returns `(ok, text)`; bad requests and failing tools become error text for the model
  - `run_tools(client, messages, registry, max_rounds=5)`: the dispatch loop, answering every tool call in a reply until the model answers in text
  - `fake_tool_transport`, `tool_call`: a scripted offline model

## How to run

```bash
# from the repository root
pytest Day-7          # 193 tests: 136 carried forward from Days 1-6, 57 new (one Day 6 test skips without Gradio), all offline

# offline demo: two tool calls in one reply, then a bad argument and a retry
python Day-7/demo.py

# a real model that supports tools
python Day-7/demo.py "How many feet is 3 km?" ollama:llama3.2
```

## What I learned

- The model only asks for a call; the program runs it and sends the result back.
- Tool arguments are model output, so check them before calling anything.
- Every call in a reply needs its own `tool` message with the matching `tool_call_id`.
- Cap the number of rounds, and do not run tools whose results can no longer be reported.

More detail: [days/day07_tool_registry/README.md](../days/day07_tool_registry/README.md)
