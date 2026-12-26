"""Day 22: scores for price predictions. Standard library only.

A price model can be wrong by a lot in dollars, or by a lot in percent, so several scores are reported.
"""

from __future__ import annotations

import math
from typing import Sequence


def _pairs(truth: Sequence[float], guess: Sequence[float]) -> list[tuple[float, float]]:
    if len(truth) != len(guess):
        raise ValueError(f"{len(truth)} true prices but {len(guess)} predictions")
    if not truth:
        raise ValueError("there is nothing to score")
    if not all(math.isfinite(value) for value in (*truth, *guess)):
        raise ValueError("prices and predictions must be finite numbers")
    return list(zip(truth, guess))


def mae(truth: Sequence[float], guess: Sequence[float]) -> float:
    """Mean absolute error, in the price's own unit."""
    return sum(abs(t - g) for t, g in _pairs(truth, guess)) / len(truth)


def rmse(truth: Sequence[float], guess: Sequence[float]) -> float:
    """Root mean squared error: like MAE, but a few big misses cost more."""
    return math.sqrt(sum((t - g) ** 2 for t, g in _pairs(truth, guess)) / len(truth))


def r2(truth: Sequence[float], guess: Sequence[float]) -> float:
    """1 is perfect, 0 is no better than always guessing the mean, below 0 is worse than that."""
    pairs = _pairs(truth, guess)
    mean = sum(truth) / len(truth)
    spread = sum((t - mean) ** 2 for t in truth)
    misses = sum((t - g) ** 2 for t, g in pairs)
    if spread == 0:  # every price is the same, so there is no mean to beat
        return 1.0 if misses == 0 else 0.0
    return 1.0 - misses / spread


def hit_rate(truth: Sequence[float], guess: Sequence[float], abs_tol: float = 40.0, rel_tol: float = 0.2) -> float:
    """Share of predictions within ``abs_tol`` of the price, or within ``rel_tol`` of it, whichever is easier.

    The pair of tolerances stops a cheap item from being judged only in percent and a dear one only in dollars.
    """
    if abs_tol < 0 or rel_tol < 0:
        raise ValueError("tolerances must not be negative")
    pairs = _pairs(truth, guess)
    close = sum(1 for t, g in pairs if abs(t - g) <= abs_tol or abs(t - g) <= rel_tol * abs(t))
    return close / len(pairs)


def evaluate(truth: Sequence[float], guess: Sequence[float], abs_tol: float = 40.0,
             rel_tol: float = 0.2) -> dict[str, float]:
    """Every score at once."""
    return {"n": len(truth), "mae": mae(truth, guess), "rmse": rmse(truth, guess), "r2": r2(truth, guess),
            "hit_rate": hit_rate(truth, guess, abs_tol, rel_tol)}
