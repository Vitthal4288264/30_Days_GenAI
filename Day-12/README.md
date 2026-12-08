# Day 12: Elo leaderboard from model battles

A self-contained snapshot. This is a new feature that does not extend Day 11's `meeting` code, so nothing is carried forward from Day 11. The borrowed files are the ones it imports: the Day 1 chat client (`llm/client.py`), the Day 5 arena (`llm/arena.py`) and the Day 3 token estimate the arena uses (`llm/tokens.py`), with a short `llm/__init__.py`. Nothing here needs `pip install`.

## What was built

- `src/genai30/leaderboard/elo.py` (136 lines, standard library only): battles, Elo ratings, bootstrap ranges, table, JSONL file
- `src/genai30/leaderboard/judge.py` (74 lines): collect answers and let a judge model compare each pair in both orders
- `src/genai30/leaderboard/__main__.py` (52 lines): `python -m genai30.leaderboard <battles.jsonl>`
- `tests/test_day12_elo_leaderboard.py`: 48 tests

## How to run

```bash
# from the repository root
pytest Day-12          # 48 tests, all offline

python Day-12/demo.py  # offline demo: scripted battles and a simulation
cd Day-12/src && python -m genai30.leaderboard ../../battles.jsonl      # rank a file of battles
```

## What I learned

- An upset moves Elo ratings more than an expected win.
- With a fixed K, the rating range does not shrink with more battles; a smaller K narrows it but moves more slowly.
- A judge that favours a position can be caught by asking twice with the answers swapped.

More detail: [days/day12_elo_leaderboard/README.md](../days/day12_elo_leaderboard/README.md)
