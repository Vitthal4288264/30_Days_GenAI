"""Day 20: the steps that turn raw records into a training set. Standard library only.

A record is a dict with a text field. Each step works alone; ``pipeline.curate`` chains them.
"""

from __future__ import annotations

import math
import random
import unicodedata
from collections import Counter
from typing import Callable, Hashable, Iterable, Mapping, Sequence

Record = dict
Key = Callable[[Record], Hashable]
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}


def squash(text: str) -> str:
    """Collapse every run of whitespace to one space."""
    return " ".join(text.split())


def fingerprint(text: str) -> str:
    """What two copies of a text share: the same words, whatever the case, spacing or Unicode form."""
    return squash(unicodedata.normalize("NFKC", text).casefold())


def group_of(by: str | Key) -> Key:
    """A field name or a function, as a function from a record to its group."""
    if callable(by):
        return by
    return lambda record: str(record.get(by, "(none)"))


def length_filter(records: Iterable[Record], min_chars: int = 1, max_chars: int | None = None,
                  text_field: str = "text") -> tuple[list[Record], list[Record], list[Record]]:
    """``(kept, too short, too long)``, judged by the length of the squashed text."""
    if max_chars is not None and max_chars < min_chars:
        raise ValueError("max_chars is smaller than min_chars")
    kept, short, long = [], [], []
    for record in records:
        size = len(squash(record[text_field]))
        if size < min_chars:
            short.append(record)
        elif max_chars is not None and size > max_chars:
            long.append(record)
        else:
            kept.append(record)
    return kept, short, long


def dedupe(records: Iterable[Record], text_field: str = "text") -> tuple[list[Record], list[Record]]:
    """``(the first copy of each text, the later copies)``, both in input order."""
    seen: set[str] = set()
    kept, copies = [], []
    for record in records:
        mark = fingerprint(record[text_field])
        (copies if mark in seen else kept).append(record)
        seen.add(mark)
    return kept, copies


def balance_weights(records: Sequence[Record], by: str | Key, power: float = 1.0) -> list[float]:
    """One weight per record, ``group size ** -power``.

    0 weighs every record the same; 1 gives every group the same total weight.
    """
    if not (math.isfinite(power) and power >= 0):
        raise ValueError("power must be finite and not negative")
    group = group_of(by)
    groups = [group(record) for record in records]
    sizes = Counter(groups)
    return [sizes[name] ** -power for name in groups]


def weighted_sample(records: Sequence[Record], n: int, weights: Sequence[float] | None = None,
                    seed: int = 0) -> list[Record]:
    """Pick ``n`` records without replacement, each draw in proportion to the weights still in the pool.

    Every record gets the key ``log(u) / weight`` and the ``n`` largest win (Efraimidis and Spirakis), so
    it is one pass and one sort. The result keeps input order. A record of weight 0 is never picked.
    """
    if n < 0:
        raise ValueError("n must not be negative")
    weights = [1.0] * len(records) if weights is None else list(weights)
    if len(weights) != len(records):
        raise ValueError("there must be one weight per record")
    if not all(math.isfinite(w) and w >= 0 for w in weights):
        raise ValueError("weights must be finite and not negative")
    rng = random.Random(f"sample:{seed}")
    keys = [(math.log(1.0 - rng.random()) / w, i) for i, w in enumerate(weights) if w > 0]
    return [records[i] for i in sorted(i for _, i in sorted(keys, reverse=True)[:n])]


def split(records: Iterable[Record], fractions: Mapping[str, float] = SPLITS, seed: int = 0,
          by: str | Key | None = None) -> dict[str, list[Record]]:
    """Shuffle into named splits. With ``by``, each split gets its share of each group.

    Records are dealt one at a time, group after group, to the split furthest below its share. The totals
    stay within one of exact, and small groups do not all land in train, as rounding each group would do.
    """
    if not (all(f >= 0 for f in fractions.values()) and math.isclose(sum(fractions.values()), 1.0)):
        raise ValueError("fractions must not be negative and must add up to 1")
    group = group_of(by) if by is not None else lambda record: None
    groups: dict[Hashable, list[Record]] = {}
    for record in records:
        groups.setdefault(group(record), []).append(record)
    rng = random.Random(f"split:{seed}")
    parts: dict[str, list[Record]] = {name: [] for name in fractions}
    dealt = 0
    for key in sorted(groups, key=repr):
        rng.shuffle(groups[key])
        for record in groups[key]:
            dealt += 1
            parts[max(fractions, key=lambda name: fractions[name] * dealt - len(parts[name]))].append(record)
    for part in parts.values():
        rng.shuffle(part)
    return parts
