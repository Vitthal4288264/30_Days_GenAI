"""Day 30, part 2: one session that owns the agents and hands back plain data, so a UI is only a thin layer on top.

``AgentSession.run()`` is the only thing a button needs: it runs the planner (fixed order) or lets a chat model call
the same steps as tools, and returns a ``RunReport`` (a table, the alerts, this run's log lines). The table and the
alert lines are read back from the shared agent log, so both modes are shown the same way.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from ..agents.log import LogEntry
from ..agents.ensemble import EnsembleAgent
from ..agents.orchestrate import orchestrate
from ..agents.planner import Candidate, Plan, PlanningAgent
from ..agents.support import load_seen, save_seen
from .notify import Hook, fan_out

MODES = ("fixed", "model")
HEADERS = ["Deal", "Listed $", "Worth $", "Discount $", "Estimators differ by $", "Result"]
OUTCOME = {"alerted": (3, "alert sent"), "notification failed": (2, "alert NOT delivered"), "alert refused": (1, "alert refused")}


class SessionBusy(RuntimeError):
    """A run is already going; the agents keep state between their steps, so two runs must not overlap."""


@dataclass(frozen=True)
class RunReport:
    mode: str
    ok: bool
    summary: str
    rows: list[list]  # HEADERS columns, biggest discount first
    alerts: list[str]
    log: str  # the lines this run wrote to the shared log


class AgentSession:
    def __init__(self, scan: Callable[[], Iterable[Candidate]], ensemble: EnsembleAgent, hooks: dict[str, Hook],
                 client=None, threshold: float = 50.0, seen_path: str | Path | None = None) -> None:
        self.log, self.client, self.seen_path, self.hook_names = ensemble.record, client, seen_path, list(hooks)
        self._listed: dict[str, Candidate] = {}
        self._lock = threading.Lock()

        def remember() -> list[Candidate]:  # the log has urls; the table wants titles and prices too
            found = list(scan())
            self._listed.update({c.url: c for c in found})
            return found

        seen = load_seen(seen_path) if seen_path else set()
        self.agent = PlanningAgent(remember, ensemble, fan_out(hooks, self.log), threshold, seen, log=self.log)

    def info(self) -> str:
        weights = ", ".join(f"{name} {w:.2f}" for name, w in self.agent.ensemble.weights.items())
        return (f"Estimators: {weights}. Alerts go to: {', '.join(self.hook_names)}. "
                f"At most {self.agent.max_alerts} alert per run; {len(self.agent.seen)} deal(s) already alerted.")

    def forget(self) -> int:
        """Clear the "already alerted" memory (and its file), so the same deals can be alerted again. Returns how many."""
        if not self._lock.acquire(blocking=False):
            raise SessionBusy("a run is already in progress")
        try:
            count = len(self.agent.seen)
            if self.seen_path:
                save_seen(self.seen_path, set())  # first, so that a file error leaves the memory as it was
            self.agent.seen.clear()
            self.log.write("session", "info", "forgot past alerts", count=count)
            return count
        finally:
            self._lock.release()

    def run(self, mode: str = "fixed", threshold: float | None = None) -> RunReport:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        if mode == "model" and self.client is None:
            raise ValueError("model mode needs a chat client")
        if threshold is not None and not (isinstance(threshold, (int, float)) and not isinstance(threshold, bool)
                                          and math.isfinite(threshold) and threshold >= 0):
            raise ValueError("the threshold must be a number, 0 or more")
        if not self._lock.acquire(blocking=False):
            raise SessionBusy("a run is already in progress")
        try:
            return self._run(mode, threshold)
        finally:
            self._lock.release()

    def _run(self, mode: str, threshold: float | None) -> RunReport:
        if threshold is not None:
            self.agent.threshold = float(threshold)
        first, plan, ok = len(self.log.entries), None, True
        try:
            if mode == "fixed":
                plan = self.agent.run()
                summary = self._summary(plan)
            else:
                summary = orchestrate(self.client, self.agent).answer or "(the model gave no summary)"
        except (ImportError, OSError, ValueError, RuntimeError) as err:  # LLMError, EnsembleError, NotifyError, ... all end up here
            ok, summary = False, f"Run failed: {type(err).__name__}: {err}"
            self.log.write("session", "error", "run failed", why=summary)
        if self.seen_path:  # saved even after a failure: an alert may have gone out before it
            try:
                save_seen(self.seen_path, self.agent.seen)
            except OSError as err:
                ok, summary = False, f"{summary} (could not save {Path(self.seen_path).name}: {err})"
                self.log.write("session", "error", "could not save the seen file", why=str(err))
        entries = self.log.entries[first:]
        return RunReport(mode, ok, summary, self._rows(entries, plan), self._alerts(entries), "\n".join(e.line() for e in entries))

    def _summary(self, plan: Plan) -> str:
        counts = f"Scanned {plan.scanned}, new {plan.fresh}, priced {len(plan.ranked)}, could not price {len(plan.failed)}."
        if plan.alerted:
            return f"{counts} Alerted: {plan.alerted.candidate.title}."
        return f"{counts} No alert: " + ("nothing new to price." if not plan.ranked else f"no discount above ${self.agent.threshold:,.2f}.")

    def _title(self, url: str) -> str:
        return self._listed[url].title if url in self._listed else url

    def _rows(self, entries: list[LogEntry], plan: Plan | None) -> list[list]:
        priced, outcome = {}, {}  # url -> what the planner logged; later entries replace earlier ones
        for e in entries:
            if e.agent != "planner":
                continue
            if e.message == "priced":
                priced[e.data["url"]] = e.data
            elif e.message in OUTCOME:
                url = e.data["url"]
                if url not in outcome or OUTCOME[e.message][0] >= OUTCOME[outcome[url][0]][0]:  # sent beats failed beats refused
                    outcome[url] = (e.message, e.data.get("why"))
        rows = []
        for url, d in sorted(priced.items(), key=lambda item: item[1]["discount"], reverse=True):
            if url in outcome:
                kind, why = outcome[url]
                result = OUTCOME[kind][1] + (f": {why}" if why else "")
            else:
                result = "beats the threshold, not alerted" if d["discount"] > self.agent.threshold else "under the threshold"
            rows.append([self._title(url), d["listed"], d["estimate"], d["discount"], d["spread"], result])
        for url, why in (plan.failed if plan else {}).items():
            rows.append([self._title(url), self._listed[url].price, "", "", "", f"could not price: {why[:100]}"])
        return rows

    def _alerts(self, entries: list[LogEntry]) -> list[str]:
        lines = []
        for e in entries:
            d = e.data
            if e.agent == "planner" and e.message == "alerted":
                lines.append(f"sent: {d['title']}, ${d['discount']:,.2f} under its estimate")
            elif e.agent == "planner" and e.message in ("alert refused", "notification failed"):
                lines.append(f"{'refused' if e.message == 'alert refused' else 'not delivered'}: {self._title(d['url'])}: {d['why']}")
            elif e.agent == "notify":
                lines.append(f"{e.message}: {d['why']}" if e.level == "warning" else e.message)
        return lines
