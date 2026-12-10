"""Day 14: what one translation attempt is worth: a status, the times, and a table to compare models.

Output is compared line by line, ignoring blank lines at the end and the amount of white space inside a line.
``rel_tol`` lets numbers differ slightly (a relative difference, or an absolute one below 1), for programs whose
float printing differs between languages. It is 0 by default: the output must match.
"""

from __future__ import annotations

from dataclasses import dataclass

STATUSES = ("ok", "wrong_output", "runtime_error", "timeout", "compile_error", "no_code")


@dataclass(frozen=True)
class Report:
    status: str  # one of STATUSES
    detail: str = ""  # why it failed, in words the model can be shown
    python_seconds: float | None = None  # only set when status is "ok": a wrong program's speed means nothing
    native_seconds: float | None = None
    compile_seconds: float | None = None

    @property
    def speedup(self) -> float | None:
        if self.status != "ok" or not self.python_seconds or not self.native_seconds:
            return None
        return self.python_seconds / self.native_seconds

    def summary(self) -> str:
        if self.status != "ok":
            lines = self.detail.strip().splitlines()
            return f"{self.status}: {lines[0][:100]}" if lines else self.status
        return f"ok: Python {self.python_seconds:.3f}s, translation {self.native_seconds:.3f}s, {self.speedup:.1f}x faster"


def _rows(text: str) -> list[list[str]]:
    rows = [line.split() for line in text.splitlines()]
    while rows and not rows[-1]:
        rows.pop()
    return rows


def _same(a: str, b: str, rel_tol: float) -> bool:
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return bool(rel_tol) and abs(x - y) <= rel_tol * max(abs(x), abs(y), 1.0)


def first_difference(expected: str, actual: str, rel_tol: float = 0.0) -> str | None:
    """None when the outputs match, otherwise the first line that differs, in words."""
    want, got = _rows(expected), _rows(actual)
    for number, (w, g) in enumerate(zip(want, got), 1):
        if len(w) != len(g) or not all(_same(a, b, rel_tol) for a, b in zip(w, g)):
            return f"line {number}: expected {' '.join(w)[:80]!r}, got {' '.join(g)[:80]!r}"
    if len(want) != len(got):
        return f"expected {len(want)} lines of output, got {len(got)}"
    return None


def _cell(value: float | None, pattern: str) -> str:
    return "-" if value is None else pattern.format(value)


def format_table(rows: dict[str, list]) -> str:
    """One line per model. A value is the list of Attempts for that model, or a string for a model that errored."""
    table = [("Model", "Result", "Tries", "Python s", "Translation s", "Speedup")]
    for name, attempts in rows.items():
        if isinstance(attempts, str):
            table.append((name, f"error: {attempts}"[:60], "-", "-", "-", "-"))
            continue
        report = attempts[-1].report
        table.append((name, report.status, str(len(attempts)), _cell(report.python_seconds, "{:.3f}"),
                      _cell(report.native_seconds, "{:.3f}"), _cell(report.speedup, "{:.1f}x")))
    widths = [max(len(row[i]) for row in table) for i in range(6)]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in table]
    lines.insert(1, "  ".join("-" * width for width in widths))
    return "\n".join(lines)
