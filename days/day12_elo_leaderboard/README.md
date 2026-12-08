# Day 12: Elo leaderboard from model battles

**Course link:** Week 4, Days 1-2 (benchmarks, leaderboards, LM Arena).

## What I built

A new package, `src/genai30/leaderboard/`, that reuses the Day 5 arena and the Day 1 `ChatClient`.

- `elo.py` (136 lines, standard library only): a `Battle` (two models and a winner or a tie), the Elo update, a leaderboard with wins, losses and ties, a bootstrap rating range, and a JSONL file to keep battles in.
- `judge.py` (74 lines): every model answers each prompt once, then a judge model compares every pair.
- `__main__.py` (52 lines): the command line, `python -m genai30.leaderboard`.

Details:

- The judge sees each pair twice with the answers swapped. A preference counts only if it survives the swap, otherwise the battle is a tie. That costs two judge calls per pair.
- Answers go to the judge as JSON, with an instruction to treat them as data. That lowers the risk of an answer steering the judge but does not remove it.
- A model that fails to answer, or a judge reply that cannot be read, is noted and skipped, not counted as a loss.
- The rating follows the order of the lines in the file. The range comes from resampled, reshuffled battles, so a rating need not sit in the middle of it.
- A bad line in the battle file is an error that names the line. The command line checks the file before it calls any model.
- No model name is built in: contestants and judge are given as `provider` or `provider:model`.

48 new tests, all offline.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day12_elo_leaderboard.py
python days/day12_elo_leaderboard/demo.py          # offline: scripted battles and a simulation

# run real battles (local Ollama here; use any models you have), then rank them
printf 'Explain a hash map in two sentences.\nWhat is 17 * 23?\n' > prompts.txt
python -m genai30.leaderboard battles.jsonl --prompts prompts.txt \
    --models ollama:<model-1> ollama:<model-2> --judge ollama:<judge-model>

# rank what is already in the file
python -m genai30.leaderboard battles.jsonl --k 8
```

Each battle line looks like this, so votes collected by hand work too:

```json
{"model_a": "one", "model_b": "two", "winner": "tie"}
```

I did not run this day against real models, so it says nothing about which model is better. A judge model has its own tastes (it may favour long answers or its own style), so use one that is not a contestant and read some of the verdicts. A self-contained snapshot lives in [`Day-12/`](../../Day-12/README.md).

## What I learned

- Elo only looks at who beat whom and how surprising that was: an upset moves ratings more than an expected win.
- With a fixed K, more battles do not make a rating settle. In the demo's simulation the ranges stay wide at K=32 even with 3000 battles, and get much narrower at K=4. A small K needs more battles to move ratings apart.
- Order matters in online Elo, so one rating without a range looks more certain than it is.
