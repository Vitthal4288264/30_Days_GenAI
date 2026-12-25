# Day 29: Multi-agent planner: an ensemble price estimator, tool orchestration and an agent log

A self-contained snapshot. The planner builds on the Day 28 deal scanner, so Day 28's code is carried forward unchanged (the `deals` and `llm` packages and its tests), and what the planner runs on is added: the new `agents` package, Day 7's `tools` registry and Day 22's `pricing` baselines (without its `__main__`, which needs the Day 20 curation package). Needs `pip install pydantic` (or `pip install -e .[structured]` from the repository root) for the scanner; the agents themselves need nothing, and there is no network or key.

## What was built

- `src/genai30/agents/log.py`: `AgentLog`, one log every agent writes to (`bind`, `where`, `format`, `to_jsonl`, `save`).
- `src/genai30/agents/weights.py`: `nonneg_weights`, blend weights that are never negative and add up to 1, in pure Python.
- `src/genai30/agents/ensemble.py`: `EnsembleAgent` (estimators that fail are skipped and logged, `min_answers`, `fit_weights`), `from_regressor`, `llm_estimator`, `parse_dollars`.
- `src/genai30/agents/planner.py`: `PlanningAgent` with three rule-keeping steps (`scan`, `estimate`, `alert`) and `run()`.
- `src/genai30/agents/orchestrate.py`: the same steps as tools for a model (`planner_tools`, `orchestrate`).
- `src/genai30/agents/support.py` and `__main__.py`: the Day 28 scanner as a source, the already-alerted file, a printout, and `python -m genai30.agents feed.json prices.jsonl`.
- `src/genai30/deals/`, `src/genai30/llm/`: Day 28's code, unchanged. `src/genai30/tools/`: Day 7 (and the Day 8 airline assistant that lives in the same package). `src/genai30/pricing/`: Day 22.
- `tests/test_day28_structured_outputs.py` (116 tests) and `tests/test_day29_multi_agent_planner.py` (147 tests), all offline.

## How to run

```bash
# from the repository root
pytest Day-29               # 263 passed with pydantic installed; 17 tests skip themselves without it
python Day-29/demo.py       # four estimators and their weights, three planner runs, a scripted model using the tools, the log
PYTHONPATH=Day-29/src python -m genai30.agents feed.json prices.jsonl --provider openai --model YOUR_MODEL --threshold 50 --seen seen.json
```

## What I learned

- The rules (priced first, never twice, one alert per run, discount above the threshold) live in the three steps, so the fixed-order run and a model using the tools cannot differ on them.
- Skipping one failing estimator keeps a run going; `min_answers` stops two estimators that know nothing from pricing a product alone.
- Weights fitted with the "adds up to 1" rule inside the solve beat the same weights fitted freely and then divided by their sum: $39.3, $51.8 and $52.0 against $49.2, $59.4 and $60.1 mean error on unseen prices (seeds 1 to 3).
- Fitted weights were about as good as the best single estimator (a little better in one seed, a little worse in two) and about twice as good as equal weights.
- A substring match ("phone" inside "headphones") in my own helper made a bargain look real; comparing with the rule behind the data found it.

More detail and the limits (never run against a real model, made-up prices, disagreement logged but not used): [days/day29_multi_agent_planner/README.md](../days/day29_multi_agent_planner/README.md)
