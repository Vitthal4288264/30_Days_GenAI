"""Day 12: an Elo leaderboard from pairwise model battles.

A battle records which of two answers was preferred. Elo turns a list of them into one rating per model.
Online Elo depends on the order of the battles, so ``bootstrap`` resamples them to show how far each
rating can move. With a fixed K that range does not shrink as battles are added; a smaller K narrows it.
Standard library only.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

INITIAL = 1500.0
SCORES = {"a": 1.0, "b": 0.0, "tie": 0.5}  # model_a's score for each possible winner


@dataclass(frozen=True)
class Battle:
    model_a: str
    model_b: str
    winner: str  # "a", "b" or "tie"

    def __post_init__(self) -> None:
        if not all(isinstance(m, str) and m.strip() for m in (self.model_a, self.model_b)):
            raise ValueError("both models need a name")
        if self.model_a == self.model_b:
            raise ValueError(f"'{self.model_a}' cannot battle itself")
        if not isinstance(self.winner, str) or self.winner not in SCORES:
            raise ValueError(f"winner must be one of {list(SCORES)}, got {self.winner!r}")


@dataclass(frozen=True)
class Standing:
    model: str
    rating: float
    wins: int
    losses: int
    ties: int

    @property
    def battles(self) -> int:
        return self.wins + self.losses + self.ties


def expected_score(rating: float, opponent: float) -> float:
    """The score Elo predicts (a win is 1, a tie 0.5). A 400 point lead means 10 to 1 odds."""
    return 1.0 / (1.0 + 10 ** ((opponent - rating) / 400))


def ratings(battles: Iterable[Battle], k: float = 32.0, initial: float = INITIAL) -> dict[str, float]:
    """Replay the battles in order. Whatever one side gains the other loses, so the average stays ``initial``."""
    if not k > 0:
        raise ValueError("k must be positive")
    table: dict[str, float] = {}
    for battle in battles:
        a = table.setdefault(battle.model_a, initial)
        b = table.setdefault(battle.model_b, initial)
        change = k * (SCORES[battle.winner] - expected_score(a, b))
        table[battle.model_a], table[battle.model_b] = a + change, b - change
    return table


def leaderboard(battles: Sequence[Battle], k: float = 32.0, initial: float = INITIAL) -> list[Standing]:
    """Best rating first; equal ratings are listed by name."""
    table = ratings(battles, k, initial)
    record = {model: {1.0: 0, 0.0: 0, 0.5: 0} for model in table}
    for battle in battles:
        score = SCORES[battle.winner]
        record[battle.model_a][score] += 1
        record[battle.model_b][1.0 - score] += 1
    rows = [Standing(m, r, record[m][1.0], record[m][0.0], record[m][0.5]) for m, r in table.items()]
    return sorted(rows, key=lambda s: (-s.rating, s.model))


def bootstrap(battles: Sequence[Battle], rounds: int = 200, seed: int = 0, k: float = 32.0,
              level: float = 0.95) -> dict[str, tuple[float, float]]:
    """A (low, high) rating range per model: resample the battles with replacement and rate each sample.

    A sample that happens to leave a model out says nothing about it, so it is not counted for that model.
    """
    if rounds < 1 or not 0 < level < 1:
        raise ValueError("rounds must be at least 1 and level between 0 and 1")
    rng = random.Random(seed)
    seen: dict[str, list[float]] = {m: [] for battle in battles for m in (battle.model_a, battle.model_b)}
    for _ in range(rounds):
        for model, rating in ratings(rng.choices(battles, k=len(battles)) if battles else [], k).items():
            seen[model].append(rating)
    tail = (1 - level) / 2
    ranges = {}
    for model, values in seen.items():
        values.sort()
        if values:
            cut = math.floor(tail * (len(values) - 1))
            ranges[model] = (values[cut], values[-1 - cut])
    return ranges


def format_leaderboard(rows: Sequence[Standing], ranges: dict[str, tuple[float, float]] | None = None) -> str:
    table = [["#", "Model", "Rating", "Range", "W", "L", "T"]]
    for place, s in enumerate(rows, 1):
        low_high = (ranges or {}).get(s.model)
        spread = f"{low_high[0]:.0f}-{low_high[1]:.0f}" if low_high else "-"
        table.append([str(place), s.model, f"{s.rating:.0f}", spread, str(s.wins), str(s.losses), str(s.ties)])
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    return "\n".join(
        "  ".join(cell.ljust(w) if i == 1 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths))).rstrip()
        for row in table)


def load_battles(path: str | Path) -> list[Battle]:
    """Read one JSON object per line. A bad line is an error that names it, never silently skipped."""
    battles = []
    for number, line in enumerate(Path(path).read_text("utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            battles.append(Battle(data["model_a"], data["model_b"], data["winner"]))
        except (ValueError, KeyError, TypeError) as err:
            raise ValueError(f"{path}, line {number}: {err!r}") from err
    return battles


def append_battles(path: str | Path, battles: Iterable[Battle]) -> None:
    """Add battles to a JSONL file, creating it if needed."""
    path = Path(path)
    old = path.read_bytes() if path.exists() else b""
    with path.open("a", encoding="utf-8") as handle:
        if old and not old.endswith(b"\n"):  # a hand-edited file may lack the last newline
            handle.write("\n")
        handle.writelines(json.dumps(asdict(b), ensure_ascii=False) + "\n" for b in battles)
