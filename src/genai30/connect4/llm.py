"""Day 13: an LLM as a Connect Four player.

Each turn is a fresh, stateless request: the rules, the board, the piece the model plays and the legal columns.
The model must end its reply with ``MOVE: <column 1-7>``. A reply that cannot be used is sent back with the
reason, up to ``retries`` times; after that the player raises ``IllegalMove`` and the game is forfeited.
"""

from __future__ import annotations

import re

from genai30.llm.client import ChatClient

from .engine import Board, IllegalMove
from .minimax import Player

SYSTEM = (
    "You are playing Connect Four against another player. The board has 7 columns, numbered 1 to 7 from left to "
    "right, and 6 rows. A piece dropped into a column falls to the lowest empty row. The first player to get four "
    "of their own pieces in a row, across, down or diagonally, wins. You may think briefly first, then end your "
    "reply with a last line of the form `MOVE: <column number>`, for example `MOVE: 4`."
)


def describe(board: Board) -> str:
    """The user message for one turn."""
    legal = ", ".join(str(c + 1) for c in sorted(board.legal_moves()))
    return (f"You play {board.to_move}. The other player plays {'O' if board.to_move == 'X' else 'X'}. "
            f"The board, top row first, with . for an empty cell:\n\n{board.render()}\n\n"
            f"Legal columns: {legal}. It is your turn.")


def parse_move(reply: str | None) -> int | None:
    """The column number (1-based, as the model wrote it) in a reply, or None when there is no single clear one.

    The last ``MOVE: n`` wins, so a model may quote the format while thinking. Without one, only a reply that is
    nothing but the number is accepted ("4", "Column 4."). A number inside a sentence is not: a wrong move from a
    misread costs more than asking again.
    """
    text = reply or ""
    tagged = re.findall(r"\bMOVE\W*(\d+)", text, re.IGNORECASE)
    if tagged:
        return int(tagged[-1])
    bare = re.fullmatch(r"\W*(?:column|col)?\W*(\d+)\W*", text.strip(), re.IGNORECASE)
    return int(bare.group(1)) if bare else None


def llm_player(client: ChatClient, retries: int = 2, **options: object) -> Player:
    """Wrap a Day 1 ``ChatClient``. ``options`` (for example temperature) go to every request.

    Network and server errors (``LLMError``) are not caught here: they say nothing about how well the model plays.
    """

    def play(board: Board) -> int:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": describe(board)}]
        legal = board.legal_moves()
        reply = ""
        for _ in range(retries + 1):
            reply = client.chat(messages, **options) or ""
            number = parse_move(reply)
            if number is not None and number - 1 in legal:
                return number - 1
            problem = "I could not find a column number" if number is None else f"column {number} is not a legal move"
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"{problem}. Legal columns: {', '.join(str(c + 1) for c in sorted(legal))}. "
                                            "End your reply with `MOVE: <column number>`."},
            ]
        raise IllegalMove(f"no legal move after {retries + 1} tries; last reply: {' '.join(reply.split())[:60]!r}")

    return play
