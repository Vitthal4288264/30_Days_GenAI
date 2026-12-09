# Day 13: Connect Four engine, minimax baseline and LLM-player harness

A self-contained snapshot. This is a new feature that does not extend Day 12's `leaderboard` code, so nothing is carried forward from Day 12. The one borrowed file is the one it imports: the Day 1 chat client (`llm/client.py`), with a short `llm/__init__.py`. Nothing here needs `pip install`.

## What was built

- `src/genai30/connect4/engine.py` (107 lines, standard library only): an immutable `Board`, legal moves, `drop`, four-in-a-row detection, render and parse
- `src/genai30/connect4/minimax.py` (72 lines): a random player and a depth-limited minimax player (alpha-beta)
- `src/genai30/connect4/llm.py` (71 lines): `llm_player`, which turns a `ChatClient` into a player (prompt, reply parsing, retries)
- `src/genai30/connect4/match.py` (119 lines): `play_game`, a round robin with both colours, standings
- `src/genai30/connect4/__main__.py` (67 lines): `python -m genai30.connect4`
- `tests/test_day13_connect_four.py`: 99 tests

## How to run

```bash
# from the repository root
pytest Day-13            # 99 tests, all offline

python Day-13/demo.py    # offline demo with scripted stand-in "models"
cd Day-13/src && python -m genai30.connect4 random minimax:1 minimax:3 --seed 1     # play a round robin
```

## What I learned

- The harness decides the score as much as the model does: what an illegal move costs, how many retries a model gets and how the board is shown all change the result, so each is a visible choice.
- Test alpha-beta pruning against a slow search with no pruning.
- Read a model's reply strictly: a retry is cheaper than playing a misread move.

More detail: [days/day13_connect_four/README.md](../days/day13_connect_four/README.md)
