"""Day 22: fit every baseline on the same training records and score them all on the same test records."""

from __future__ import annotations

import math
from typing import Mapping, Protocol, Sequence

from .metrics import evaluate


class Regressor(Protocol):
    def fit(self, texts: Sequence[str], prices: Sequence[float]): ...

    def predict(self, texts: Sequence[str]) -> list[float]: ...


def to_xy(records: Sequence[Mapping], text_field: str = "text",
          price_field: str = "price") -> tuple[list[str], list[float]]:
    """Texts and prices from records, naming the first record that cannot be used."""
    texts, prices = [], []
    for number, record in enumerate(records, 1):
        text, price = record.get(text_field), record.get(price_field)
        if not isinstance(text, str):
            raise ValueError(f"record {number}: '{text_field}' must be text")
        if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price) or price < 0:
            raise ValueError(f"record {number}: '{price_field}' must be a number that is not negative")
        texts.append(text)
        prices.append(float(price))
    return texts, prices


def compare(models: Mapping[str, Regressor], train: Sequence[Mapping], test: Sequence[Mapping], *,
            text_field: str = "text", price_field: str = "price", abs_tol: float = 40.0,
            rel_tol: float = 0.2) -> list[dict]:
    """One row of scores per model, in the order given. The test records are never seen while fitting."""
    train_x, train_y = to_xy(train, text_field, price_field)
    test_x, test_y = to_xy(test, text_field, price_field)
    rows = []
    for name, model in models.items():
        model.fit(train_x, train_y)
        rows.append({"model": name, **evaluate(test_y, model.predict(test_x), abs_tol, rel_tol)})
    return rows


def format_table(rows: Sequence[Mapping]) -> str:
    head = f"{'model':<18}{'MAE':>10}{'RMSE':>10}{'R2':>8}{'hit rate':>10}"
    lines = [f"{row['model']:<18}{row['mae']:>10.2f}{row['rmse']:>10.2f}{row['r2']:>8.3f}{row['hit_rate']:>10.1%}"
             for row in rows]
    return "\n".join([head, *lines])
