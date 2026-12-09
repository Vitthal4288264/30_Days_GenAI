"""Command line: ``python -m genai30.connect4 random minimax:3 ollama:<model>`` plays every pair, both colours."""

from __future__ import annotations

import argparse
import sys
from typing import Callable, Sequence

from genai30.llm.client import ChatClient, LLMError

from .engine import Board
from .llm import llm_player
from .match import Fixture, format_standings, play_round_robin, standings
from .minimax import Player, minimax_player, random_player

DEFAULT_DEPTH = 4


def build_player(spec: str, args: argparse.Namespace) -> Player:
    """``random``, ``minimax`` or ``minimax:<depth>``; anything else is a model, ``provider`` or ``provider:model``."""
    kind, _, rest = spec.partition(":")
    if kind == "random":
        return random_player(args.seed)
    if kind == "minimax":
        depth = int(rest) if rest.isdigit() else (DEFAULT_DEPTH if not rest else 0)
        if depth < 1:
            raise ValueError(f"minimax needs a depth of 1 or more, like minimax:3 (got {spec!r})")
        return minimax_player(depth)
    options = {} if args.temperature is None else {"temperature": args.temperature}
    return llm_player(ChatClient(kind, rest or None), args.retries, **options)


def main(argv: Sequence[str] | None = None, build: Callable[..., Player] = build_player) -> int:
    parser = argparse.ArgumentParser(prog="python -m genai30.connect4", description="Play Connect Four players against each other.")
    parser.add_argument("players", nargs="+", help="random, minimax[:depth], or a model as provider[:model]")
    parser.add_argument("--rounds", type=int, default=1, help="games per ordered pair; every pair plays both colours")
    parser.add_argument("--seed", type=int, help="seed for the random player")
    parser.add_argument("--retries", type=int, default=2, help="how often a model may retry an unusable reply")
    parser.add_argument("--temperature", type=float, help="sent to models only when given")
    parser.add_argument("--moves", action="store_true", help="also print each game's moves and final board")
    args = parser.parse_args(argv)

    def report(fixture: Fixture) -> None:  # progress goes to stderr as each game ends, so a slow model run shows life
        print(f"{fixture.x} (X) vs {fixture.o} (O): {fixture.game.summary()}", file=sys.stderr)
        if args.moves:
            print("  moves: " + " ".join(str(c + 1) for c in fixture.game.moves), file=sys.stderr)
            print("  " + Board.from_moves(fixture.game.moves).render(numbers=False).replace("\n", "\n  "), file=sys.stderr)

    try:
        if len(set(args.players)) != len(args.players):
            raise ValueError("list each player once")
        if args.rounds < 1:
            raise ValueError("--rounds must be at least 1")
        players = {spec: build(spec, args) for spec in args.players}  # a bad spec or a missing key fails before any game
        fixtures = play_round_robin(players, args.rounds, report)
        print(format_standings(standings(list(players), fixtures)))
        unplayed = sum(f.game.end == "error" for f in fixtures)
        if unplayed:
            print(f"{unplayed} game(s) not played because a model call failed; they are not in the table", file=sys.stderr)
    except (LLMError, OSError, ValueError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
