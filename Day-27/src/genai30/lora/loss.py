"""Day 27: cross-entropy, perplexity and a base-vs-tuned comparison. Standard library only.

A language model's loss on a text is the mean of -ln p(token | the tokens before it) over the tokens scored, in nats.
Perplexity is exp(loss): the number of equally likely tokens the model is, on average, choosing between. A model that
knows nothing about a vocabulary of V tokens has loss ln V and perplexity V, which is the number to beat. Two models are
comparable only on the same tokens, so both must use one tokenizer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

Z95 = 1.96  # the two-sided 95% point of the normal distribution
TIE = 1e-6  # per-example losses closer than this (nats) are float noise, not a win
ROUNDING = 1e-6  # a log-probability may exceed 0 by this much through float rounding


def log_softmax(logits: Sequence[float]) -> list[float]:
    """ln of the softmax, as x - logsumexp(x), so large logits do not overflow."""
    top = max(logits)
    shift = top + math.log(sum(math.exp(x - top) for x in logits))
    return [x - shift for x in logits]


def logprob_of(logits: Sequence[float], target: int) -> float:
    """ln p(target) when the model's scores for the next token are ``logits``."""
    if not 0 <= target < len(logits):
        raise ValueError(f"target {target} is outside the {len(logits)} tokens of the vocabulary")
    return log_softmax(logits)[target]


def _checked(logprobs: Sequence[float]) -> Sequence[float]:
    if not len(logprobs):
        raise ValueError("no tokens to score")
    bad = next((x for x in logprobs if not math.isfinite(x) or x > ROUNDING), None)
    if bad is not None:
        raise ValueError(f"{bad} is not a log-probability: it must be a finite number that is 0 or less")
    return logprobs


def cross_entropy(logprobs: Sequence[float]) -> float:
    """The mean negative log-probability, in nats, of the tokens that actually came next."""
    return math.fsum(-x for x in _checked(logprobs)) / len(logprobs)


def perplexity(loss: float) -> float:
    """exp(loss); infinity instead of an OverflowError for a hopeless model."""
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


def bits_per_token(loss: float) -> float:
    return loss / math.log(2)


@dataclass(frozen=True)
class Score:
    """Many examples scored together. ``loss`` is the total negative log-probability over the total tokens, so a long
    reply weighs more than a short one, and ``perplexity`` is exp of that, not the mean of the examples' perplexities."""

    examples: int
    tokens: int
    nll: float  # summed over every token, in nats

    @property
    def loss(self) -> float:
        return self.nll / self.tokens

    @property
    def perplexity(self) -> float:
        return perplexity(self.loss)

    @property
    def bits(self) -> float:
        return bits_per_token(self.loss)


def score(examples: Sequence[Sequence[float]]) -> Score:
    """``examples`` holds, for each example, the log-probabilities of the tokens scored."""
    if not examples:
        raise ValueError("no examples to score")
    return Score(len(examples), sum(len(_checked(e)) for e in examples), math.fsum(-x for e in examples for x in e))


@dataclass(frozen=True)
class Comparison:
    base: Score
    tuned: Score
    deltas: tuple[float, ...]  # per example: the tuned model's mean loss minus the base model's, so below 0 is better

    @property
    def wins(self) -> int:
        return sum(d < -TIE for d in self.deltas)

    @property
    def losses(self) -> int:
        return sum(d > TIE for d in self.deltas)

    @property
    def ties(self) -> int:
        return len(self.deltas) - self.wins - self.losses

    @property
    def mean_delta(self) -> float:
        return math.fsum(self.deltas) / len(self.deltas)

    @property
    def stderr(self) -> float:
        """The standard error of ``mean_delta``; NaN for a single example. The examples are paired, so differences in how
        hard each one is cancel out."""
        n = len(self.deltas)
        if n < 2:
            return math.nan
        mean = self.mean_delta
        return math.sqrt(math.fsum((d - mean) ** 2 for d in self.deltas) / (n - 1) / n)

    @property
    def verdict(self) -> str:
        """From a rough 95% interval (a normal approximation: trust it from about 30 examples)."""
        half = Z95 * self.stderr
        if not half >= 0:  # NaN
            return "no clear difference (one example is not enough)"
        if self.mean_delta + half < 0:
            return "tuned is better"
        return "tuned is worse" if self.mean_delta - half > 0 else "no clear difference"

    def to_dict(self) -> dict:
        """Plain numbers for JSON; a perplexity too large to represent is null."""
        finite = lambda x: x if math.isfinite(x) else None  # noqa: E731
        side = lambda s: {"loss": s.loss, "perplexity": finite(s.perplexity), "bits_per_token": s.bits}  # noqa: E731
        return {"examples": self.base.examples, "tokens": self.base.tokens, "base": side(self.base), "tuned": side(self.tuned),
                "wins": self.wins, "losses": self.losses, "ties": self.ties, "mean_delta": self.mean_delta,
                "stderr": finite(self.stderr), "verdict": self.verdict}

    def format(self) -> str:
        b, t = self.base, self.tuned
        margin = f"+/- {Z95 * self.stderr:.4f} " if len(self.deltas) > 1 else ""
        row = lambda name, x, y, spec: f"{name:15}{x:{spec}}{y:{spec}}{y - x:+{spec}}"  # noqa: E731
        return "\n".join([
            f"scored {b.tokens:,} tokens in {b.examples} examples",
            f"{'':15}{'base':>11}{'tuned':>11}{'change':>11}",
            row("loss (nats)", b.loss, t.loss, "11.4f"),
            f"{'perplexity':15}{b.perplexity:11.2f}{t.perplexity:11.2f}{t.perplexity / b.perplexity:10.3f}x",
            row("bits per token", b.bits, t.bits, "11.3f"),
            f"tuned is better on {self.wins} of {b.examples} examples, worse on {self.losses}, level on {self.ties}",
            f"mean change per example {self.mean_delta:+.4f} {margin}nats: {self.verdict}"])


def compare_logprobs(base: Sequence[Sequence[float]], tuned: Sequence[Sequence[float]]) -> Comparison:
    """Two scorings of the same examples: for each, the log-probabilities of the same tokens under each model."""
    if len(base) != len(tuned):
        raise ValueError(f"the base model scored {len(base)} examples and the tuned model {len(tuned)}")
    for i, (a, b) in enumerate(zip(base, tuned), 1):
        if len(a) != len(b):
            raise ValueError(f"example {i}: {len(a)} tokens under the base model, {len(b)} under the tuned one; "
                             "both must score the same tokens, so they need the same tokenizer")
    deltas = tuple(cross_entropy(b) - cross_entropy(a) for a, b in zip(base, tuned))
    return Comparison(score(base), score(tuned), deltas)
