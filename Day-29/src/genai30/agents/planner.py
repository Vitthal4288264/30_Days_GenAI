"""Day 29, part 4: the planning agent. It runs the other agents (scan, estimate, alert) and keeps the log.

``PlanningAgent.run()`` calls the three steps in a fixed order; ``orchestrate.py`` hands the same steps to a chat
model as tools instead. The rules live in the steps, not in the caller, so nothing can alert on a deal that was
never scanned, never priced, or does not beat the threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable

from .ensemble import EnsembleAgent, EnsembleError, Estimate
from .log import AgentLog


@dataclass(frozen=True)
class Candidate:
    title: str
    description: str  # what the estimators read; it should not contain the discount claim
    price: float  # what it costs now
    url: str


@dataclass(frozen=True)
class Opportunity:
    candidate: Candidate
    estimate: Estimate

    @property
    def discount(self) -> float:
        return self.estimate.price - self.candidate.price


@dataclass(frozen=True)
class Plan:
    scanned: int  # listings the scanner returned
    fresh: int  # of those, not alerted before
    ranked: list[Opportunity]  # priced ones, biggest discount first
    failed: dict[str, str]  # url -> why it could not be priced
    alerted: Opportunity | None


def _money(amount: float) -> str:
    return f"-${-amount:,.2f}" if amount < 0 else f"${amount:,.2f}"


class PlanningAgent:
    name = "planner"

    def __init__(self, scan: Callable[[], Iterable[Candidate]], ensemble: EnsembleAgent,
                 notify: Callable[[Opportunity], None], threshold: float = 50.0, seen: set[str] | None = None,
                 max_alerts: int = 1, log: AgentLog | None = None) -> None:
        if not math.isfinite(threshold) or max_alerts < 1:
            raise ValueError("threshold must be a finite number and max_alerts at least 1")
        self.source, self.ensemble, self.notify = scan, ensemble, notify
        self.threshold, self.max_alerts = threshold, max_alerts
        self.seen = seen if seen is not None else set()  # urls already alerted; the caller may keep it between runs
        self.record = log if log is not None else ensemble.record
        self.log = self.record.bind(self.name)
        self._found, self._scanned, self._estimated, self._alerts = 0, {}, {}, 0

    def start(self) -> None:
        """Begin a run: the alert count starts again from zero (``seen`` is kept)."""
        self._alerts = 0

    # -- the three steps -------------------------------------------------------------------------------------------
    def scan(self) -> list[Candidate]:
        """Ask the scanner for listings; drop ones alerted before and repeats of the same url."""
        found = list(self.source())
        self._found, self._scanned, self._estimated = len(found), {}, {}
        for candidate in found:
            if candidate.url not in self.seen:
                self._scanned.setdefault(candidate.url, candidate)
        self.log.info("scanned", found=len(found), fresh=len(self._scanned))
        return list(self._scanned.values())

    def estimate(self, url: str) -> Opportunity:
        candidate = self._scanned.get(url)
        if candidate is None:
            raise ValueError(f"{url} is not in the last scan; call scan first and use a url from it")
        found = Opportunity(candidate, self.ensemble.estimate(candidate.description))
        self._estimated[url] = found
        self.log.info("priced", url=url, listed=candidate.price, estimate=round(found.estimate.price, 2),
                      discount=round(found.discount, 2), spread=round(found.estimate.spread, 2))
        return found

    def alert(self, url: str) -> Opportunity:
        """Notify about one priced deal. Refused unless it beats the threshold and the alert cap is not reached."""
        found = self._estimated.get(url)
        reason = None
        if found is None:
            reason = f"{url} has not been priced in the last scan"
        elif url in self.seen:
            reason = f"{url} was already alerted"
        elif self._alerts >= self.max_alerts:
            reason = f"already sent {self._alerts} alert(s); the limit is {self.max_alerts}"
        elif found.discount <= self.threshold:
            reason = f"discount {_money(found.discount)} does not beat the threshold {_money(self.threshold)}"
        if reason:
            self.log.warning("alert refused", url=url, why=reason)
            raise ValueError(reason)
        try:
            self.notify(found)
        except Exception as err:  # not marked as seen, so the next run tries again
            self.log.error("notification failed", url=url, why=f"{type(err).__name__}: {err}")
            raise
        self.seen.add(url)
        self._alerts += 1
        self.log.info("alerted", url=url, title=found.candidate.title, discount=round(found.discount, 2))
        return found

    # -- the fixed order -------------------------------------------------------------------------------------------
    def run(self) -> Plan:
        """Scan, price everything new, alert about the biggest discount if it beats the threshold."""
        self.start()
        fresh, failed = self.scan(), {}
        for candidate in fresh:
            try:
                self.estimate(candidate.url)
            except EnsembleError as err:
                failed[candidate.url] = str(err)
        ranked = sorted(self._estimated.values(), key=lambda o: o.discount, reverse=True)  # ties keep feed order
        alerted = None
        if ranked and ranked[0].discount > self.threshold:
            alerted = self.alert(ranked[0].candidate.url)
        else:
            self.log.info("nothing beat the threshold", threshold=self.threshold, priced=len(ranked))
        return Plan(self._found, len(fresh), ranked, failed, alerted)
