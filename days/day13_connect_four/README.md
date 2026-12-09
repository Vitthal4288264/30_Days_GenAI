# Day 13: Connect Four engine, minimax baseline and LLM-player harness

**Course link:** Week 4, Day 1 (a Connect Four reasoning benchmark).

## What I built

A new package, `src/genai30/connect4/`, that reuses the Day 1 `ChatClient`. A game with fixed rules gives an
objective score, so no judge model is needed (Day 12 needed one).

- `engine.py` (107 lines, standard library only): an immutable `Board` (a 42-character string), legal moves, `drop`, four-in-a-row detection, text rendering and parsing.
- `minimax.py` (72 lines): the baselines. A random player and a depth-limited minimax player (negamax with alpha-beta pruning).
- `llm.py` (71 lines): `llm_player(client)` turns a `ChatClient` into a player. It builds the prompt, reads the reply and retries.
- `match.py` (119 lines): `play_game`, a round robin where every pair meets with both colours, and standings.
- `__main__.py` (67 lines): `python -m genai30.connect4`.

Details:

- A player is any function from a `Board` to a column, so a model, minimax and a random player are interchangeable.
- The 69 possible lines of four are built once. After a drop only the lines through the new piece are checked. A test compares that shortcut, a full scan and an independent coordinate-based check on 150 random games. Another checks that no line wraps from the end of one row to the start of the next.
- Minimax scores an unfinished position by counting lines that only one side can still fill, plus a bonus for the middle column. The score is zero-sum, a win that comes sooner scores higher, and ties go to the middle. A test checks that pruning gives the same score as a search with no pruning.
- Each model turn is a fresh request: the rules, the board with columns numbered 1-7, which piece the model plays and the legal columns. The reply must end with `MOVE: <column>`.
- A reply that cannot be used (no number, a full column, a column that does not exist) goes back to the model with the reason, up to `--retries` times (default 2). After that the model forfeits and the other side wins.
- Only the last `MOVE: n` counts, so a model may quote the format while thinking. Without a tag, a reply that is just a number ("4", "Column 4.") is accepted; a number inside a sentence is not, so "two in a row, 2 more to go" is asked again instead of played as column 2.
- A failed call (HTTP error, dropped connection) is not a bad move. The game is marked `error`, is not in the standings, and the command line says how many were not played. This matches Day 12.
- A win is 1 point and a draw 0.5. No model name is built in: players are `random`, `minimax[:depth]` or `provider[:model]`.

99 new tests, all offline. They cover the rules in every direction, a drawn game, parsing, the retry conversation, forfeits, errors, standings and the command line. I also broke the code on purpose in nine places (row wrap-around, a missing full-column check, a bad pruning window, an off-by-one column, a forfeit given to the wrong side and so on) and each break made a test fail.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day13_connect_four.py
python days/day13_connect_four/demo.py     # offline: scripted stand-in "models"

# minimax baselines against each other
python -m genai30.connect4 random minimax:1 minimax:3 --seed 1 --moves

# a real model (local Ollama here; keys for other providers come from the environment as on Day 1)
python -m genai30.connect4 minimax:2 minimax:4 ollama:<model> --rounds 2 --temperature 0
```

The offline run of the first command prints this table (and one line per game on stderr):

```
Player     Games  Won  Drawn  Lost  Forfeits  Points
---------  -----  ---  -----  ----  --------  ------
minimax:3      4    4      0     0         0       4
minimax:1      4    2      0     2         0       2
random         4    0      0     4         0       0
```

I did not run this day against a real model, so it says nothing about how well any model plays. The demo's "models" are scripted stand-ins that show how the harness reads replies, retries and forfeits. A self-contained snapshot lives in [`Day-13/`](../../Day-13/README.md).

## What I learned

- The harness decides the score as much as the model does. Whether an illegal move loses the game, how many retries a model gets, how the board is drawn and whether columns count from 0 or 1 all change the result. I made each a visible choice (a forfeit, `--retries`, one prompt) instead of hiding it.
- Pruning is easy to get subtly wrong and still plays plausible moves, so the useful test is to compare it with a slow search that has none.
- Reading a model's reply strictly costs a retry; reading it loosely can play the wrong move and blame the model for it. For a benchmark I would rather pay the retry.
- Every pair plays both colours because moving first is normally an advantage in Connect Four. A depth-limited minimax is a baseline, not a perfect player: it only looks a few moves ahead.
