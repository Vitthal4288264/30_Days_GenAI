"""Chain the Day 20 steps, say what each one removed, and read and write JSONL."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .steps import (SPLITS, Key, Record, balance_weights, dedupe, group_of, length_filter, split,
                    weighted_sample)


@dataclass
class Report:
    loaded: int = 0
    invalid: int = 0
    too_short: int = 0
    too_long: int = 0
    duplicates: int = 0
    not_sampled: int = 0
    splits: dict[str, int] = field(default_factory=dict)
    before: Counter = field(default_factory=Counter)  # records per group, before sampling
    after: Counter = field(default_factory=Counter)  # and after it

    def format(self) -> str:
        names = ("loaded", "invalid", "too_short", "too_long", "duplicates", "not_sampled")
        lines = [f"{name.replace('_', ' '):<12}{getattr(self, name):>7}" for name in names]
        lines += [f"{name:<12}{size:>7}" for name, size in self.splits.items()]
        if self.before:
            total, kept = sum(self.before.values()), sum(self.after.values()) or 1
            lines.append("group: share before sampling -> after")
            lines += [f"  {name}: {count / total:.1%} -> {self.after[name] / kept:.1%}"
                      for name, count in self.before.most_common()]
        return "\n".join(lines)


def curate(records: Sequence[Record], *, text_field: str = "text", min_chars: int = 1,
           max_chars: int | None = None, sample: int | None = None, by: str | Key | None = None,
           power: float = 1.0, fractions: Mapping[str, float] = SPLITS,
           seed: int = 0) -> tuple[dict[str, list[Record]], Report]:
    """Filter by length, dedupe, sample (balanced over ``by``) and split (stratified on ``by``)."""
    valid = [record for record in records if isinstance(record.get(text_field), str)]
    fitting, short, long = length_filter(valid, min_chars, max_chars, text_field)
    unique, copies = dedupe(fitting, text_field)
    chosen = unique
    if sample is not None:
        weights = None if by is None else balance_weights(unique, by, power)
        chosen = weighted_sample(unique, sample, weights, seed)
    parts = split(chosen, fractions, seed, by)
    report = Report(loaded=len(records), invalid=len(records) - len(valid), too_short=len(short),
                    too_long=len(long), duplicates=len(copies), not_sampled=len(unique) - len(chosen),
                    splits={name: len(part) for name, part in parts.items()})
    if by is not None:
        group = group_of(by)
        report.before = Counter(map(group, unique))
        report.after = Counter(map(group, chosen))
    return parts, report


def _refuse(constant: str) -> float:
    raise ValueError(f"{constant} is not allowed in JSON")


def read_jsonl(path: str | Path) -> list[Record]:
    """One object per line; blank lines are skipped and a bad line is named."""
    records = []
    # Iterate the file, not str.splitlines(): that also breaks on U+2028, which JSON strings may hold.
    with open(path, encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line, parse_constant=_refuse)  # NaN would only fail on writing
            except ValueError as err:
                raise ValueError(f"{path} line {number}: not JSON ({getattr(err, 'msg', err)})") from None
            if not isinstance(record, dict):
                raise ValueError(f"{path} line {number}: not a JSON object")
            records.append(record)
    return records


def write_jsonl(path: str | Path, records: Iterable[Record]) -> None:
    """Write UTF-8 JSONL. A value JSON cannot hold (such as NaN) fails before the file is touched."""
    data = "".join(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records)
    payload = data.encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
