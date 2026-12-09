"""Day 13: the baselines an LLM is measured against: a random player and a depth-limited minimax player.

A player is any function from a ``Board`` to a column (0-6). Minimax looks ``depth`` moves ahead with
alpha-beta pruning and scores the positions it cannot finish by counting open lines.
"""

from __future__ import annotations

import random
from typing import Callable

from .engine import COLS, WINDOWS, Board

Player = Callable[[Board], int]
WIN = 10_000  # a won game outweighs anything the line counting can add up to
LINE_VALUE = {2: 2, 3: 5}  # a line of four cells holding only my pieces: worth more the fuller it is


def evaluate(board: Board, piece: str) -> int:
    """How good the position looks for ``piece``. It is zero-sum: swapping the piece flips the sign."""
    other = "O" if piece == "X" else "X"
    score = 3 * (board.cells[3::COLS].count(piece) - board.cells[3::COLS].count(other))  # the middle column
    for window in WINDOWS:
        line = "".join(board.cells[i] for i in window)
        mine, theirs = line.count(piece), line.count(other)
        if theirs == 0:
            score += LINE_VALUE.get(mine, 0)
        elif mine == 0:
            score -= LINE_VALUE.get(theirs, 0)
    return score


def _negamax(board: Board, depth: int, alpha: int, beta: int) -> int:
    """The value for the player to move. A win found sooner (more depth left) scores higher."""
    if board.winner:  # the player who just moved has four in a row
        return -(WIN + depth)
    moves = board.legal_moves()
    if not moves:
        return 0  # a full board with no winner
    if depth == 0:
        return evaluate(board, board.to_move)
    best = -WIN * 2
    for col in moves:
        best = max(best, -_negamax(board.drop(col), depth - 1, -beta, -alpha))
        alpha = max(alpha, best)
        if alpha >= beta:
            break
    return best


def search(board: Board, depth: int) -> tuple[int, int]:
    """The best column and its score for the player to move. Ties go to the column nearest the middle."""
    if depth < 1:
        raise ValueError("depth must be at least 1")
    moves = board.legal_moves()
    if not moves:
        raise ValueError("no legal moves: the game is over")
    best_col, best_score = moves[0], -WIN * 2
    for col in moves:
        score = -_negamax(board.drop(col), depth - 1, -WIN * 2, -best_score)
        if score > best_score:
            best_col, best_score = col, score
    return best_col, best_score


def minimax_player(depth: int = 4) -> Player:
    return lambda board: search(board, depth)[0]


def random_player(seed: int | None = None) -> Player:
    rng = random.Random(seed)
    return lambda board: rng.choice(board.legal_moves())
