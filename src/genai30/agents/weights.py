"""Day 29, part 2: how much to trust each estimator. Blend weights by least squares in pure Python, no numpy."""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def solve(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    """Solve ``matrix @ x = vector`` by Gaussian elimination with partial pivoting; ValueError when it is singular.

    "Singular" is judged against the largest entry, so the rows should be on a similar scale (as a Gram matrix is).
    """
    n = len(vector)
    rows = [[*map(float, row), float(value)] for row, value in zip(matrix, vector)]
    scale = max((abs(v) for row in rows for v in row[:n]), default=0.0) or 1.0  # "zero" is relative to the numbers given
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) <= 1e-13 * scale:
            raise ValueError("the system has no single solution")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(col + 1, n):
            factor = rows[r][col] / rows[col][col]
            rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col])]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (rows[r][n] - sum(rows[r][c] * x[c] for c in range(r + 1, n))) / rows[r][r]
    return x


def nonneg_weights(columns: Mapping[str, Sequence[float]], targets: Sequence[float], ridge: float = 1e-9) -> dict[str, float]:
    """Weights that are never negative and add up to 1, chosen so ``sum(w * column)`` is closest to ``targets``.

    Least squares with the "adds up to 1" rule inside the solve (a Lagrange multiplier), so the result is a true
    blend: it stays between its columns and is never rescaled afterwards. While a weight comes out negative, the most
    negative column is dropped and the rest are solved again. This is a heuristic, not exact: it can keep a column
    that the best answer would drop. A tiny ridge keeps two identical columns from making the system singular, so
    they share their weight. Every name is returned, dropped ones with 0.0.
    """
    names = list(columns)
    if not names or not targets or any(len(columns[n]) != len(targets) for n in names):
        raise ValueError("need at least one column, and as many values in each as there are targets")
    if not all(math.isfinite(v) for n in names for v in columns[n]) or not all(math.isfinite(t) for t in targets):
        raise ValueError("columns and targets must be finite numbers")
    active = names[:]
    while True:
        n = len(active)
        gram = [[sum(a * b for a, b in zip(columns[i], columns[j])) for j in active] for i in active]
        size = sum(gram[k][k] for k in range(n)) / n  # dividing by it makes the ridge and the sum row scale-free
        if size <= 0:
            raise ValueError("every estimate is zero, so there is nothing to weigh")
        system = [[gram[i][j] / size + (ridge if i == j else 0.0) for j in range(n)] + [1.0] for i in range(n)]
        system.append([1.0] * n + [0.0])  # the last row says: the weights add up to 1
        pull = [sum(a * t for a, t in zip(columns[i], targets)) / size for i in active] + [1.0]
        weights = dict(zip(active, solve(system, pull)[:n]))  # the last unknown is the multiplier, not a weight
        negative = [(w, name) for name, w in weights.items() if w < 0]
        if not negative:
            return {name: weights.get(name, 0.0) for name in names}
        active.remove(min(negative)[1])
