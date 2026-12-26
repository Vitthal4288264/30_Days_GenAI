"""Day 3: token counting, context-window checks and cost estimates.

Standard library only. The default counter is a fast heuristic: a rough estimate that is
not calibrated against any real tokenizer. ``tiktoken_counter`` gives exact OpenAI-style
counts when the optional ``tokens`` extra is installed. Context sizes and prices are never
hard-coded: you pass a ``ModelSpec`` or load a JSON file of them, because both change all
the time.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

from .client import Message

Counter = Callable[[str], int]

# letters-only words, digit groups (BPE tokenizers split digits in 3s), newline runs, other symbols
_PIECE = re.compile(r"[A-Za-z]+|\d{1,3}|\n+|[^\sA-Za-z\d]")


def heuristic_tokens(text: str) -> int:
    """Estimate tokens without a tokenizer: ~5 letters per token, 1 per symbol, digit group or newline run."""
    total = 0
    for piece in _PIECE.findall(text):
        total += math.ceil(len(piece) / 5) if piece[0].isalpha() and piece.isascii() else 1
    return total


def tiktoken_counter(encoding: str = "cl100k_base") -> Counter:
    """Exact counts through the optional ``tiktoken`` package (imported lazily)."""
    try:
        import tiktoken
    except ImportError as err:
        raise ImportError("tiktoken is not installed; run: pip install -e .[tokens]") from err
    enc = tiktoken.get_encoding(encoding)
    # disallowed_special=() so text that looks like a special token is counted, not rejected
    return lambda text: len(enc.encode(text, disallowed_special=()))


def count_messages(
    messages: Iterable[Message],
    counter: Counter = heuristic_tokens,
    per_message: int = 3,
    reply_priming: int = 3,
) -> int:
    """Tokens for a chat request: content and role of each message plus the framing overhead.

    The overhead (3 per message, 3 to prime the reply) matches OpenAI's published rule of thumb;
    other providers differ slightly, so treat the result as an estimate.
    """
    total = reply_priming
    for message in messages:
        total += per_message + counter(message.get("role", "")) + counter(message.get("content") or "")
    return total


@dataclass(frozen=True)
class ModelSpec:
    """What a model offers and charges. Prices are USD per million tokens; 0 means free (local models)."""

    context_window: int
    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0

    def __post_init__(self) -> None:
        if self.context_window < 1:
            raise ValueError("context_window must be positive")
        if self.input_per_mtok < 0 or self.output_per_mtok < 0:
            raise ValueError("prices must not be negative")


def load_specs(text: str) -> dict[str, ModelSpec]:
    """Parse ``{"name": {"context_window": 8192, "input_per_mtok": 0.1, "output_per_mtok": 0.4}}``."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("specs JSON must be an object mapping model name to its spec")
    specs = {}
    for name, entry in data.items():
        if not isinstance(entry, Mapping) or "context_window" not in entry:
            raise ValueError(f"spec for {name!r} needs a context_window")
        try:
            specs[name] = ModelSpec(**entry)
        except TypeError as err:  # unknown or misspelt key
            raise ValueError(f"bad spec for {name!r}: {err}") from err
    return specs


@dataclass(frozen=True)
class Estimate:
    input_tokens: int
    output_tokens: int
    input_cost: float
    output_cost: float
    context_window: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def total_cost(self) -> float:
        return self.input_cost + self.output_cost

    @property
    def headroom(self) -> int:
        """Tokens left in the window; negative means the call is too big."""
        return self.context_window - self.total_tokens

    @property
    def fits(self) -> bool:
        return self.headroom >= 0


def estimate_cost(spec: ModelSpec, input_tokens: int, output_tokens: int) -> Estimate:
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("token counts must not be negative")
    return Estimate(
        input_tokens,
        output_tokens,
        input_tokens * spec.input_per_mtok / 1_000_000,
        output_tokens * spec.output_per_mtok / 1_000_000,
        spec.context_window,
    )


def estimate_call(
    messages: list[Message],
    spec: ModelSpec,
    max_output_tokens: int = 1000,
    counter: Counter = heuristic_tokens,
) -> Estimate:
    """Worst-case estimate: the whole input plus a full ``max_output_tokens`` reply."""
    return estimate_cost(spec, count_messages(messages, counter), max_output_tokens)


def trim_history(
    messages: list[Message], max_input_tokens: int, counter: Counter = heuristic_tokens
) -> list[Message]:
    """Keep every system message and as many of the newest other messages as fit, in original order."""
    system = [m for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]
    used = count_messages(system, counter)
    kept: list[Message] = []
    for message in reversed(rest):
        cost = count_messages([message], counter, reply_priming=0)
        if used + cost > max_input_tokens:
            break  # stop at the first miss so the kept history stays contiguous
        kept.append(message)
        used += cost
    if rest and not kept:
        raise ValueError("the newest message alone does not fit in max_input_tokens")
    keep_ids = {id(m) for m in system + kept}
    return [m for m in messages if id(m) in keep_ids]


def format_estimate(est: Estimate, label: str = "call") -> str:
    status = "fits" if est.fits else f"OVER by {-est.headroom}"
    return (
        f"{label}: {est.input_tokens} in + {est.output_tokens} out = {est.total_tokens} of "
        f"{est.context_window} tokens ({status}), ~${est.total_cost:.4f}"
    )
