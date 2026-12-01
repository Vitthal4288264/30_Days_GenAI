# Day 5: Multi-model arena

**Course link:** Week 2, Day 1 (using several model APIs side by side, and letting one LLM talk to another).

## What I built

One standard-library module, `src/genai30/llm/arena.py` (143 lines), on top of the Day 1 `ChatClient`. It does three things.

**1. One prompt, many models.** `run_arena(prompt, clients, system=None)` sends the same question to every client and returns a `Result` per model: `label`, `model`, `answer`, `seconds` and `error`.

- The calls run in threads, so the wait is the slowest model rather than the sum. `parallel=False` runs them one by one.
- A model that fails (HTTP 429, a dropped connection, an odd response) becomes a row with an `error`. The others still answer. Programming errors are not swallowed.
- Results keep the order of the `clients` mapping, whichever model finishes first.
- `clients_from_specs(["ollama:llama3.2", "openrouter:some/model"])` builds the clients from `provider` or `provider:model` strings. Only the first colon splits, so `ollama:llama3.2:1b` works.

**2. A comparison table.** `format_table(results)` prints model, seconds, estimated answer tokens (the Day 3 heuristic) and the first line of each answer, with a `fastest:` footer. `fastest(results)` returns that winner, ignoring failures.

```
Model            Seconds  Tokens~  Answer
---------------  -------  -------  ------------------------------------------------
small-and-quick     0.05       18  Models read numbers, so text is cut into piec...
big-and-careful     0.25       49  Neural networks only handle numbers, so the t...
rate-limited        0.10        -  ERROR: HTTP 429: rate limit exceeded
fastest: small-and-quick (0.05s)
```

**3. LLM vs LLM.** `converse(first, second, opening, turns=4)` lets two `Speaker(label, client, system)` objects talk. `first` opens with a fixed line (no model call), then the sides alternate. Each side sees its own earlier lines as `assistant` and the other side's lines as `user` (`perspective(...)` builds that view). It is a generator, so a UI can show each turn as it arrives and stop early. `format_transcript(turns)` joins the turns into text.

21 new tests, all offline. They cover the same prompt reaching every model, failure isolation, timing with an injected clock, true concurrency (two calls must be in flight together to pass a `threading.Barrier`), result order, table layout, spec parsing, role flipping, laziness and early stop.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day05_model_arena.py

# offline demo: three scripted fake models with made-up latencies, then two fake models chatting
python days/day05_model_arena/demo.py

# real models: a question, then two or more provider[:model] specs (keys come from the environment)
python days/day05_model_arena/demo.py "Explain tokens in two sentences." ollama:llama3.2 openai:<model>
python days/day05_model_arena/demo.py --chat "Is a tiny LLM worth building?" ollama:llama3.2 gemini:<model>
```

In code:

```python
from genai30.llm import clients_from_specs, run_arena, format_table

clients = clients_from_specs(["ollama:llama3.2", "ollama:llama3.2:1b"])
print(format_table(run_arena("Why is the sky blue?", clients, system="Answer in two sentences.")))
```

To see what a run will cost first, pass each prompt to the Day 3 `estimate_call`. A self-contained snapshot of this day lives in [`Day-5/`](../../Day-5/README.md).

## What I learned

- The OpenAI-compatible protocol is what makes an arena cheap to build. Every model takes the same request, and only the base URL, key and model name change. The whole comparison is a loop over clients.
- Latency here is the wall-clock time of one whole call, from request to full reply. One run is noisy because of network, queueing and cold starts, so treat the numbers as a snapshot. For chat UIs, time to first token (what Day 4 streaming gives you) matters more than total time.
- Model calls wait on the network, so threads are the simplest way to overlap them. The injected `clock` and the `parallel` flag keep the tests deterministic.
- A comparison tool has to expect failure. Rate limits and outages are normal, and one dead model should show up as a row, not stop the run.
- In an LLM-vs-LLM chat each model must see itself as the assistant and the other as the user, so the roles flip between the two views. Because every turn resends the whole history, the cost grows roughly with the square of the number of turns. Cap `turns`, and use the Day 3 `trim_history` for long runs.
- Some APIs insist that the first non-system message comes from the user. In `converse` the opening speaker's first message is `assistant`, which works with OpenAI-style servers but could need a placeholder user message elsewhere.
