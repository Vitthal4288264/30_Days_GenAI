"""Day 29, part 3: the ensemble estimator agent. Several estimators each guess a price; one weighted answer comes out.

An estimator is any function ``text -> price``: a Day 22 baseline, a model call, a rule. One that raises or answers
nonsense is skipped and logged, so a single bad estimator does not stop the run.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

from .log import AgentLog
from .weights import nonneg_weights

Estimator = Callable[[str], float]


class EnsembleError(RuntimeError):
    """Too few estimators answered, or the weights could not be fitted."""


@dataclass(frozen=True)
class Estimate:
    price: float
    parts: dict[str, float]  # what each estimator that answered said
    failed: dict[str, str]  # each one that did not, and why

    @property
    def spread(self) -> float:
        """How far apart the answers are (highest minus lowest); 0 with one answer. A large spread means "unsure"."""
        return max(self.parts.values()) - min(self.parts.values())


class EnsembleAgent:
    name = "ensemble"

    def __init__(self, estimators: Mapping[str, Estimator], weights: Mapping[str, float] | None = None,
                 min_answers: int = 1, log: AgentLog | None = None) -> None:
        if not estimators:
            raise ValueError("an ensemble needs at least one estimator")
        if not 1 <= min_answers <= len(estimators):
            raise ValueError("min_answers must be between 1 and the number of estimators")
        self.estimators, self.min_answers = dict(estimators), min_answers
        self.record = log if log is not None else AgentLog()
        self.log = self.record.bind(self.name)
        self.weights = {name: 1.0 for name in self.estimators}
        if weights is not None:
            self.set_weights(weights)

    def set_weights(self, weights: Mapping[str, float]) -> None:
        if set(weights) != set(self.estimators):
            raise ValueError("weights must name every estimator, and only those")
        values = list(weights.values())
        if not all(isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) and w >= 0 for w in values):
            raise ValueError("weights must be finite numbers that are not negative")
        if sum(values) <= 0:
            raise ValueError("at least one weight must be positive")
        self.weights = {name: float(weights[name]) for name in self.estimators}

    def _ask(self, text: str) -> tuple[dict[str, float], dict[str, str]]:
        parts, failed = {}, {}
        for name, estimator in self.estimators.items():
            try:
                value = float(estimator(text))
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{value} is not a usable price")
                parts[name] = value
            except Exception as err:  # one estimator failing must not stop the others
                failed[name] = f"{type(err).__name__}: {err}"
        return parts, failed

    def estimate(self, description: str) -> Estimate:
        """The weighted mean of the answers. Weights are renormalised over the estimators that answered."""
        parts, failed = self._ask(description)
        for name, why in failed.items():
            self.log.warning(f"{name} gave no estimate", why=why)
        if len(parts) < self.min_answers:
            self.log.error("too few estimates", answered=len(parts), needed=self.min_answers)
            raise EnsembleError(f"{len(parts)} of {len(self.estimators)} estimators answered, {self.min_answers} needed: {failed}")
        total = sum(self.weights[name] for name in parts)
        if total <= 0:
            self.log.warning("every estimator that answered has weight 0; using equal weights", answered=sorted(parts))
        share = {name: self.weights[name] / total if total > 0 else 1 / len(parts) for name in parts}
        price = sum(share[name] * value for name, value in parts.items())
        self.log.info("estimated", price=round(price, 2), parts={n: round(v, 2) for n, v in parts.items()})
        return Estimate(price, parts, failed)

    def fit_weights(self, texts: Iterable[str], prices: Iterable[float]) -> dict[str, float]:
        """Learn the weights from texts with known prices (not the ones the estimators were trained on)."""
        texts, prices = list(texts), [float(p) for p in prices]
        if not texts or len(texts) != len(prices):
            raise ValueError("need the same, non-zero number of texts and prices")
        if not all(math.isfinite(p) and p >= 0 for p in prices):
            raise ValueError("prices must be finite and not negative")
        columns: dict[str, list[float]] = {name: [] for name in self.estimators}
        for number, text in enumerate(texts, 1):
            parts, failed = self._ask(text)
            if failed:
                raise EnsembleError(f"cannot fit weights, text {number}: {failed}")
            for name, value in parts.items():
                columns[name].append(value)
        self.set_weights(nonneg_weights(columns, prices))
        self.log.info("fitted weights", weights={n: round(w, 3) for n, w in self.weights.items()}, examples=len(texts))
        return dict(self.weights)


def from_regressor(model) -> Estimator:
    """Use a fitted Day 22 baseline (anything with ``predict(list_of_texts) -> list_of_prices``) as an estimator."""
    return lambda text: model.predict([text])[0]


MONEY = re.compile(r"(?:\$|USD\s?)\s*(\d[\d,]*(?:\.\d+)?)")
BARE = re.compile(r"\s*(\d[\d,]*(?:\.\d+)?)\s*(?:dollars|USD)?\s*\.?\s*")
ASK = "What does this product usually cost in US dollars? Reply with just the price, such as $49.99.\n\n{text}"


def parse_dollars(reply: str) -> float:
    """One dollar amount from a reply: a bare number, or exactly one ``$`` amount. A range or chatter is refused."""
    bare = BARE.fullmatch(reply)
    amounts = {bare.group(1)} if bare else set(MONEY.findall(reply))
    if len(amounts) != 1:
        raise ValueError(f"expected one price in the reply, got {reply[:60]!r}")
    return float(amounts.pop().replace(",", ""))


def llm_estimator(client, system: str | None = None) -> Estimator:
    """An estimator that asks a chat model. A reply with no price, or with two different ones, raises."""
    return lambda text: parse_dollars(client.ask(ASK.format(text=text), system=system))
