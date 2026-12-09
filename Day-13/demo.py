"""Connect Four, offline. Usage: python demo.py

The "models" here are scripted stand-ins, written into this file, so the output shows how the harness handles
replies, retries, illegal moves and standings. It says nothing about how well a real LLM plays.
To try a real one: python -m genai30.connect4 random minimax:3 ollama:<model>
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.connect4 import (Board, describe, format_standings, llm_player, minimax_player, parse_move, play_game,
                              play_round_robin, random_player, standings)
from genai30.llm.client import ChatClient


def scripted_model(answer, log=None) -> ChatClient:
    """A client whose reply comes from ``answer(prompt, attempt)``. ``attempt`` counts the retries within one turn."""
    state = {"prompt": None, "attempt": 0}

    def transport(url, headers, payload):
        if log is not None:
            log.append(list(payload["messages"]))  # a copy: the player keeps adding to its own list
        prompt = payload["messages"][1]["content"]
        state["attempt"] = state["attempt"] + 1 if prompt == state["prompt"] else 0
        state["prompt"] = prompt
        return {"choices": [{"message": {"content": answer(prompt, state["attempt"])}}]}

    return ChatClient("ollama", transport=transport)


def leftmost(prompt, attempt):
    first = re.search(r"Legal columns: (\d+)", prompt).group(1)
    return f"I will take the left-most column that is open.\nMOVE: {first}"


def stubborn(prompt, attempt):
    return "The middle column is always best.\nMOVE: 4"  # it says so even when column 4 is full


def forgetful(prompt, attempt):
    """Forgets the answer format on the first try of a turn, and gets it right when told."""
    return "Hmm, let me think about the board." if attempt == 0 else "MOVE: 4"


def main() -> int:
    print("== 1. The engine: minimax (looks 3 moves ahead) against a random player ==")
    game = play_game(minimax_player(3), random_player(seed=5))
    print(Board.from_moves(game.moves).render())
    print(f"{game.summary()}\nmoves (1-7): {' '.join(str(c + 1) for c in game.moves)}\n")

    print("== 2. What a model is sent, and how its replies are read ==")
    print(describe(Board.from_moves([3, 3, 2])), end="\n\n")
    for reply in ("MOVE: 4", "Column 4.", "The format is MOVE: 1 but I choose\nMOVE: 5", "3 or 4", "I remove 3 pieces"):
        print(f"  {reply!r:55} -> {parse_move(reply)}")

    print("\n== 3. An unusable reply is sent back with the reason; a model that never complies forfeits ==")
    sent = []
    column = llm_player(scripted_model(forgetful, sent))(Board()) + 1
    print(f"forgetful model plays column {column} on its second try. After its first reply it was told:")
    print("  " + sent[1][-1]["content"])
    game = play_game(llm_player(scripted_model(stubborn), retries=1), minimax_player(2))
    print(f"stubborn model as X against minimax:2 (both stack column 4 until it is full):\n  {game.summary()}\n")

    print("== 4. A round robin: every pair plays twice, once with each colour ==")
    players = {
        "random": random_player(seed=2),
        "minimax:1": minimax_player(1),
        "minimax:3": minimax_player(3),
        "leftmost-model": llm_player(scripted_model(leftmost)),
        "stubborn-model": llm_player(scripted_model(stubborn), retries=1),
    }
    print(format_standings(standings(list(players), play_round_robin(players))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
