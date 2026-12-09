"""Day 13: play games between players and rank them.

How a game can end: ``four`` (someone has four in a row), ``full`` (a draw), ``forfeit`` (a player gave an illegal
move, so the other side wins) or ``error`` (a model call failed). Like the Day 12 leaderboard, an error is nobody's
loss: that game is left out of the standings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from genai30.llm.client import LLMError

from .engine import Board, IllegalMove
from .minimax import Player


@dataclass(frozen=True)
class Game:
    moves: tuple[int, ...]  # columns 0-6, in order
    winner: str | None  # "X" or "O"; None for a draw or an error
    end: str  # "four", "full", "forfeit" or "error"
    note: str = ""

    def summary(self) -> str:
        count = f"{len(self.moves)} moves"
        if self.end == "error":
            return f"not played: {self.note}"
        if self.end == "forfeit":
            return f"{self.winner} won, {self.note} (after {count})"
        return f"{self.winner} won with four in a row in {count}" if self.winner else f"draw, the board is full ({count})"


def play_game(x: Player, o: Player) -> Game:
    """``x`` moves first. A move that breaks the rules loses the game; a failed model call ends it unplayed."""
    players = {"X": x, "O": o}
    board, moves = Board(), []
    while not board.over:
        mover = board.to_move
        try:
            col = players[mover](board)
            board = board.drop(col)
        except IllegalMove as err:
            return Game(tuple(moves), "O" if mover == "X" else "X", "forfeit", f"{mover} forfeited: {err}")
        except (LLMError, OSError) as err:
            return Game(tuple(moves), None, "error", f"{mover} could not move: {err}")
        moves.append(col)
    return Game(tuple(moves), board.winner, "four" if board.winner else "full")


@dataclass(frozen=True)
class Fixture:
    x: str  # the name of the player who moved first
    o: str
    game: Game


def play_round_robin(players: Mapping[str, Player], rounds: int = 1,
                     on_game: Callable[[Fixture], None] | None = None) -> list[Fixture]:
    """Every ordered pair meets ``rounds`` times, so each player gets both colours equally often."""
    if len(players) < 2:
        raise ValueError("a round robin needs at least two players")
    fixtures = []
    for _ in range(rounds):
        for first in players:
            for second in players:
                if first != second:
                    fixtures.append(Fixture(first, second, play_game(players[first], players[second])))
                    if on_game:
                        on_game(fixtures[-1])
    return fixtures


@dataclass
class Standing:
    name: str
    wins: int = 0
    draws: int = 0
    losses: int = 0
    forfeits: int = 0  # losses that came from an illegal move; also counted in ``losses``

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def points(self) -> float:
        return self.wins + 0.5 * self.draws


def standings(names: Sequence[str], fixtures: Sequence[Fixture]) -> list[Standing]:
    """A win is 1 point and a draw 0.5. Best first; ties go to more wins, then the name."""
    table = {name: Standing(name) for name in names}
    for fixture in fixtures:
        game = fixture.game
        if game.end == "error":
            continue
        if game.winner is None:
            table[fixture.x].draws += 1
            table[fixture.o].draws += 1
            continue
        winner, loser = (fixture.x, fixture.o) if game.winner == "X" else (fixture.o, fixture.x)
        table[winner].wins += 1
        table[loser].losses += 1
        table[loser].forfeits += game.end == "forfeit"
    return sorted(table.values(), key=lambda s: (-s.points, -s.wins, s.name))


def format_standings(table: Sequence[Standing]) -> str:
    rows = [("Player", "Games", "Won", "Drawn", "Lost", "Forfeits", "Points")]
    rows += [(s.name, str(s.games), str(s.wins), str(s.draws), str(s.losses), str(s.forfeits), f"{s.points:g}")
             for s in table]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]

    def line(row: tuple[str, ...]) -> str:
        return "  ".join([row[0].ljust(widths[0])] + [cell.rjust(w) for cell, w in zip(row[1:], widths[1:])])

    return "\n".join([line(rows[0]), "  ".join("-" * w for w in widths)] + [line(row) for row in rows[1:]])
