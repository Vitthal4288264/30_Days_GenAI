# Day 5: Multi-model arena

A self-contained snapshot: the Day 1 client, the Day 2 summarizer, the Day 3 token estimator and the Day 4 streaming client and brochure generator carried forward (only `genai30/llm/__init__.py` changed, to export the new names), plus the Day 5 arena. Nothing here needs `pip install`.

## What was built

- `src/genai30/llm/arena.py` (143 lines, standard library only)
  - `run_arena(prompt, clients, system=None)`: one prompt to many models, in parallel threads; returns a `Result` per model (`label`, `model`, `answer`, `seconds`, `error`) in input order, and a failing model becomes an error row instead of stopping the run
  - `clients_from_specs(["ollama:llama3.2", ...])`: build clients from `provider` or `provider:model` strings
  - `format_table(results)` and `fastest(results)`: latency and answer table with a `fastest:` footer
  - `converse(first, second, opening, turns=4)`: a lazy LLM-vs-LLM conversation between two `Speaker`s; each side sees itself as `assistant` and the other as `user` (`perspective`), and `format_transcript` prints it

## How to run

```bash
# from the repository root
pytest Day-5          # 109 tests: 6 from Day 1, 15 from Day 2, 28 from Day 3, 39 from Day 4, 21 new, all offline

# offline demo: three scripted fake models with made-up latencies, then two fake models chatting
python Day-5/demo.py

# real models: a question, then two or more provider[:model] specs (needs keys in the environment)
python Day-5/demo.py "Explain tokens in two sentences." ollama:llama3.2 openai:<model>
python Day-5/demo.py --chat "Is a tiny LLM worth building?" ollama:llama3.2 gemini:<model>
```

## What I learned

- OpenAI-compatible APIs make an arena a plain loop over clients: the request is identical, only the URL, key and model differ.
- Latency is the wall-clock time of one whole call, and a single run is noisy. Time to first token matters more for chat.
- A comparison must treat failure as a normal result (rate limit, outage) and keep going.
- In an LLM-vs-LLM chat the roles flip between the two views, and the whole history is resent every turn, so the cost grows quickly with the number of turns.

More detail: [days/day05_model_arena/README.md](../days/day05_model_arena/README.md)
