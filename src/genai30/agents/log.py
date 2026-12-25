"""Day 29, part 1: one shared log for every agent, so a whole run can be read, filtered and saved."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

LEVELS = ("info", "warning", "error")


@dataclass(frozen=True)
class LogEntry:
    at: float  # seconds since the log was created
    agent: str
    level: str
    message: str
    data: dict = field(default_factory=dict)

    def line(self) -> str:
        extra = f"  {json.dumps(self.data, default=str, ensure_ascii=False)}" if self.data else ""
        return f"{self.at:7.2f}s  {self.agent:<9} {self.level:<8} {self.message}{extra}"


class AgentLog:
    """Every agent writes here, in order. ``bind(name)`` gives an agent its own writer; ``echo`` sees each line as it happens."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, echo: Callable[[str], None] | None = None) -> None:
        self.entries: list[LogEntry] = []
        self._clock, self._echo, self._start = clock, echo, clock()

    def write(self, agent: str, level: str, message: str, /, **data: object) -> LogEntry:
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, not {level!r}")
        entry = LogEntry(round(self._clock() - self._start, 6), agent, level, message, dict(data))
        self.entries.append(entry)
        if self._echo:
            self._echo(entry.line())
        return entry

    def bind(self, agent: str) -> "AgentLogger":
        return AgentLogger(self, agent)

    def where(self, agent: str | None = None, level: str | None = None) -> list[LogEntry]:
        return [e for e in self.entries if (agent is None or e.agent == agent) and (level is None or e.level == level)]

    def format(self) -> str:
        return "\n".join(entry.line() for entry in self.entries)

    def to_jsonl(self) -> str:
        return "".join(json.dumps(asdict(e), default=str, ensure_ascii=False) + "\n" for e in self.entries)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_jsonl(), encoding="utf-8")


class AgentLogger:
    """One agent's view of the shared log: ``log.info("scanned", found=5)``."""

    def __init__(self, log: AgentLog, agent: str) -> None:
        self.log, self.agent = log, agent

    def info(self, message: str, **data: object) -> LogEntry:
        return self.log.write(self.agent, "info", message, **data)

    def warning(self, message: str, **data: object) -> LogEntry:
        return self.log.write(self.agent, "warning", message, **data)

    def error(self, message: str, **data: object) -> LogEntry:
        return self.log.write(self.agent, "error", message, **data)
