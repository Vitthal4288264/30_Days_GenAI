"""Day 22: three price baselines that share one interface: ``fit(texts, prices)`` then ``predict(texts)``.

1. ``MeanBaseline``: ignore the text and guess the typical price. Every other model has to beat this.
2. ``RidgeBaseline``: linear regression on bag-of-words counts, solved in pure Python.
3. ``ForestBaseline``: a random forest on the same counts (needs scikit-learn, imported only when used).
"""

from __future__ import annotations

import math
import statistics
from typing import Iterable, Sequence

from .features import BagOfWords, Row


def _prices(prices: Iterable[float]) -> list[float]:
    values = [float(price) for price in prices]
    if not values:
        raise ValueError("there are no prices to learn from")
    if not all(math.isfinite(price) and price >= 0 for price in values):
        raise ValueError("prices must be finite and not negative")
    return values


def _pair(texts: Iterable[str], prices: Iterable[float]) -> tuple[list[str], list[float]]:
    texts, values = list(texts), _prices(prices)
    if len(texts) != len(values):
        raise ValueError(f"{len(texts)} texts but {len(values)} prices")
    return texts, values


def _target(prices: list[float], log: bool) -> list[float]:
    return [math.log1p(price) for price in prices] if log else prices


def _price(value: float, log: bool) -> float:
    """Back to dollars. A price is never negative, and expm1 of a huge guess is capped instead of raising."""
    return max(0.0, math.expm1(min(value, 700.0)) if log else value)


class MeanBaseline:
    """Predict one number for everything: the mean price, or the median, which an outlier cannot drag around."""

    def __init__(self, statistic: str = "mean") -> None:
        if statistic not in ("mean", "median"):
            raise ValueError("statistic must be 'mean' or 'median'")
        self.statistic, self.value = statistic, None

    def fit(self, texts: Iterable[str], prices: Iterable[float]) -> "MeanBaseline":
        _, values = _pair(texts, prices)
        self.value = statistics.fmean(values) if self.statistic == "mean" else statistics.median(values)
        return self

    def predict(self, texts: Iterable[str]) -> list[float]:
        if self.value is None:
            raise RuntimeError("call fit() first")
        return [self.value for _ in texts]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _ridge(rows: list[Row], y: list[float], n: int, alpha: float, tol: float, max_iter: int) -> list[float]:
    """Minimise ``sum (y - bias - w.x)^2 + alpha * |w|^2`` by conjugate gradient; the last entry is the bias.

    CG only needs "matrix times vector", which a sparse row list gives in one pass, so no matrix is built.
    The bias has no penalty: a shop's average price should not be shrunk toward zero.
    """
    def times(v: list[float]) -> list[float]:
        out = [alpha * value for value in v[:n]] + [0.0]
        for row in rows:
            s = v[n] + sum(v[j] * x for j, x in row.items())
            for j, x in row.items():
                out[j] += x * s
            out[n] += s
        return out

    b = [0.0] * (n + 1)
    for row, target in zip(rows, y):
        for j, x in row.items():
            b[j] += x * target
        b[n] += target
    solution, residual = [0.0] * (n + 1), b[:]
    direction, left = residual[:], _dot(residual, residual)
    stop = tol * tol * _dot(b, b)
    for _ in range(max_iter):
        if left <= stop:
            break
        moved = times(direction)
        curvature = _dot(direction, moved)
        if curvature <= 0:  # a direction the data cannot see; nothing more to learn
            break
        step = left / curvature
        solution = [s + step * d for s, d in zip(solution, direction)]
        residual = [r - step * m for r, m in zip(residual, moved)]
        now = _dot(residual, residual)
        direction = [r + (now / left) * d for r, d in zip(residual, direction)]
        left = now
    return solution


class RidgeBaseline:
    """Linear regression on word counts, with an L2 penalty ``alpha`` so rare words cannot get huge weights.

    ``log_target`` fits ``log(1 + price)``, which suits prices that multiply (brand times product) rather than add.
    """

    def __init__(self, alpha: float = 1.0, max_features: int | None = 1000, min_df: int = 1, binary: bool = False,
                 log_target: bool = False, tol: float = 1e-9, max_iter: int = 1000) -> None:
        if not (math.isfinite(alpha) and alpha >= 0):
            raise ValueError("alpha must be finite and not negative")
        self.alpha, self.log_target, self.tol, self.max_iter = alpha, log_target, tol, max_iter
        self.words = BagOfWords(max_features, min_df, binary)
        self.weights: list[float] | None = None
        self.bias = 0.0

    def fit(self, texts: Iterable[str], prices: Iterable[float]) -> "RidgeBaseline":
        texts, values = _pair(texts, prices)
        rows = self.words.fit(texts).transform(texts)
        solved = _ridge(rows, _target(values, self.log_target), len(self.words.vocabulary), self.alpha,
                        self.tol, self.max_iter)
        self.weights, self.bias = solved[:-1], solved[-1]
        return self

    def predict(self, texts: Iterable[str]) -> list[float]:
        if self.weights is None:
            raise RuntimeError("call fit() first")
        return [_price(self.bias + sum(self.weights[j] * x for j, x in row.items()), self.log_target)
                for row in self.words.transform(texts)]

    def top_words(self, n: int = 5) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        """``(words that raise the price most, words that lower it most)`` with their weights."""
        if self.weights is None:
            raise RuntimeError("call fit() first")
        scored = sorted(((word, self.weights[i]) for word, i in self.words.vocabulary.items()), key=lambda p: p[1])
        return scored[::-1][:n], scored[:n]


def _sklearn():
    try:
        from scipy.sparse import csr_matrix
        from sklearn.ensemble import RandomForestRegressor
    except ImportError as err:
        raise ImportError("the random forest needs scikit-learn: pip install -e .[ml]") from err
    return RandomForestRegressor, csr_matrix


class ForestBaseline:
    """A random forest of regression trees on word counts. Unlike the linear model it can learn "this word
    matters only next to that one". Extra keyword arguments go to scikit-learn's ``RandomForestRegressor``."""

    def __init__(self, n_trees: int = 100, max_features: int | None = 1000, min_df: int = 1, binary: bool = False,
                 log_target: bool = False, seed: int = 0, **forest_options) -> None:
        self.n_trees, self.log_target, self.seed, self.forest_options = n_trees, log_target, seed, forest_options
        self.words = BagOfWords(max_features, min_df, binary)
        self.forest = None

    def _matrix(self, texts: Iterable[str], csr_matrix):
        data, indices, indptr = [], [], [0]
        for row in self.words.transform(texts):
            for j in sorted(row):
                indices.append(j)
                data.append(row[j])
            indptr.append(len(indices))
        return csr_matrix((data, indices, indptr), shape=(len(indptr) - 1, len(self.words.vocabulary)))

    def fit(self, texts: Iterable[str], prices: Iterable[float]) -> "ForestBaseline":
        forest_class, csr_matrix = _sklearn()
        texts, values = _pair(texts, prices)
        self.words.fit(texts)
        if not self.words.vocabulary:
            raise ValueError("the training texts hold no words to learn from")
        self.forest = forest_class(n_estimators=self.n_trees, random_state=self.seed, **self.forest_options)
        self.forest.fit(self._matrix(texts, csr_matrix), _target(values, self.log_target))
        return self

    def predict(self, texts: Iterable[str]) -> list[float]:
        if self.forest is None:
            raise RuntimeError("call fit() first")
        _, csr_matrix = _sklearn()
        return [_price(float(value), self.log_target) for value in self.forest.predict(self._matrix(texts, csr_matrix))]
