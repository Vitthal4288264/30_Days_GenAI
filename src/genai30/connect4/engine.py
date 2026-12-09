"""Day 13: a Connect Four engine. Standard library only.

A board is an immutable 42-character string, top row first: ``.`` is empty, ``X`` moves first, ``O`` second.
Columns are numbered from 0 inside the code; the prompts shown to a model count from 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Iterable

ROWS, COLS = 6, 7
EMPTY = "."
CENTER_FIRST = (3, 2, 4, 1, 5, 0, 6)  # the middle columns are the strongest, so search them first


class IllegalMove(ValueError):
    """A move that the rules do not allow: no such column, a full column, or a game that is over."""


def _windows() -> tuple[tuple[int, ...], ...]:
    """Every run of four cells in a line (24 across, 21 down, 12 + 12 diagonal), as flat indexes."""
    found = []
    for row in range(ROWS):
        for col in range(COLS):
            for d_row, d_col in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if 0 <= row + 3 * d_row < ROWS and 0 <= col + 3 * d_col < COLS:
                    found.append(tuple((row + i * d_row) * COLS + col + i * d_col for i in range(4)))
    return tuple(found)


WINDOWS = _windows()
WINDOWS_AT = {i: tuple(w for w in WINDOWS if i in w) for i in range(ROWS * COLS)}


@dataclass(frozen=True)
class Board:
    cells: str = EMPTY * (ROWS * COLS)  # row 0 is the top row
    last: int | None = field(default=None, compare=False)  # index of the piece dropped last: a shortcut for winner

    @property
    def to_move(self) -> str:
        return "X" if self.cells.count("X") == self.cells.count("O") else "O"

    @property
    def moves_played(self) -> int:
        return ROWS * COLS - self.cells.count(EMPTY)

    def legal_moves(self) -> tuple[int, ...]:
        """Columns that still have room, middle columns first. Empty once the game is over."""
        if self.winner:
            return ()
        return tuple(c for c in CENTER_FIRST if self.cells[c] == EMPTY)

    @cached_property
    def winner(self) -> str | None:
        """"X" or "O" once someone has four in a row. After a drop, only the windows through that piece are checked."""
        for a, b, c, d in WINDOWS if self.last is None else WINDOWS_AT[self.last]:
            if self.cells[a] != EMPTY and self.cells[a] == self.cells[b] == self.cells[c] == self.cells[d]:
                return self.cells[a]
        return None

    @property
    def full(self) -> bool:
        return EMPTY not in self.cells[:COLS]

    @property
    def over(self) -> bool:
        return self.winner is not None or self.full

    def drop(self, col: int) -> "Board":
        """The board after the player to move drops a piece into ``col`` (0-6). Raises IllegalMove."""
        if not isinstance(col, int) or not 0 <= col < COLS:
            raise IllegalMove(f"column {col!r} does not exist")
        if self.winner:
            raise IllegalMove("the game is over")
        if self.cells[col] != EMPTY:
            raise IllegalMove(f"column {col + 1} is full")
        index = next(r * COLS + col for r in range(ROWS - 1, -1, -1) if self.cells[r * COLS + col] == EMPTY)
        return Board(self.cells[:index] + self.to_move + self.cells[index + 1 :], index)

    def render(self, numbers: bool = True) -> str:
        """Plain text, top row first, with column numbers 1-7 above it."""
        rows = [" ".join(self.cells[r * COLS : (r + 1) * COLS]) for r in range(ROWS)]
        return "\n".join(([" ".join(str(c + 1) for c in range(COLS))] if numbers else []) + rows)

    @classmethod
    def from_moves(cls, columns: Iterable[int]) -> "Board":
        board = cls()
        for col in columns:
            board = board.drop(col)
        return board

    @classmethod
    def parse(cls, text: str) -> "Board":
        """Read a board drawn like ``render`` without the number line: six rows of seven cells, whitespace ignored."""
        cells = "".join(text.split())
        if len(cells) != ROWS * COLS or set(cells) - set("XO" + EMPTY):
            raise ValueError(f"expected {ROWS} rows of {COLS} cells made of X, O and {EMPTY}")
        if cells.count("X") - cells.count("O") not in (0, 1):
            raise ValueError("X moves first, so there must be as many X as O, or one more")
        for col in range(COLS):
            column = cells[col::COLS]  # top to bottom
            if EMPTY in column.lstrip(EMPTY):
                raise ValueError(f"column {col + 1} has a piece with a gap under it")
        return cls(cells)
