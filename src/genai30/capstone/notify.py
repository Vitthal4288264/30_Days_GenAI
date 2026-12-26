"""Day 30, part 1: the notification hook. A hook is ``hook(opportunity) -> None`` and raises when nothing got out.

A hook goes into ``PlanningAgent(notify=...)``. The planner marks a url as seen only after the hook returned, so a
hook that raises means "try again next run". Standard library only.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping
from urllib.parse import urlsplit

from ..agents.log import AgentLog
from ..agents.planner import Opportunity

Hook = Callable[[Opportunity], None]
Post = Callable[[str, bytes, float], None]  # url, JSON body, timeout in seconds; raises on any failure


class NotifyError(RuntimeError):
    """No notification got out."""


def alert_text(found: Opportunity) -> str:
    c = found.candidate
    return f"{c.title} is ${c.price:,.2f}, worth about ${found.estimate.price:,.2f} (${found.discount:,.2f} less) {c.url}"


def _record(found: Opportunity) -> dict:
    c = found.candidate
    return {"title": c.title, "listed": c.price, "estimate": round(found.estimate.price, 2),
            "discount": round(found.discount, 2), "url": c.url}


def console_hook(write: Callable[[str], None] = print) -> Hook:
    return lambda found: write("ALERT: " + alert_text(found))


def file_hook(path: str | Path, clock: Callable[[], float] = time.time) -> Hook:
    """Append one JSON line per alert. Another program can follow the file (``tail -f``) and forward it."""
    file = Path(path)

    def hook(found: Opportunity) -> None:
        at = datetime.fromtimestamp(clock(), timezone.utc).isoformat(timespec="seconds")
        with file.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"at": at, **_record(found)}, ensure_ascii=False) + "\n")

    return hook


def _post(url: str, body: bytes, timeout: float) -> None:
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as reply:  # a 4xx or 5xx answer raises HTTPError
        reply.read(1024)


def webhook_hook(url: str, post: Post | None = None, timeout: float = 10.0) -> Hook:
    """POST ``{"text", "title", "listed", "estimate", "discount", "url"}`` as JSON; ``text`` is the one-line message.

    The url may hold a secret token, so errors and logs name the host only.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("a webhook url must start with http:// or https:// and name a host")
    if not timeout > 0:
        raise ValueError("timeout must be above 0 seconds")
    send, host = post or _post, parts.hostname

    def hook(found: Opportunity) -> None:
        body = json.dumps({"text": alert_text(found), **_record(found)}, ensure_ascii=False).encode("utf-8")
        try:
            send(url, body, timeout)
        except Exception as err:
            why = str(err).replace(url, "[webhook url]")
            raise NotifyError(f"webhook {host} failed: {type(err).__name__}: {why}") from None  # no chained error: it could show the url

    return hook


def fan_out(hooks: Mapping[str, Hook], log: AgentLog | None = None) -> Hook:
    """Send through every hook. One that fails is logged and the others still run; only when all fail does it raise."""
    if not hooks:
        raise ValueError("fan_out needs at least one hook")
    record = (log if log is not None else AgentLog()).bind("notify")
    chosen = dict(hooks)

    def hook(found: Opportunity) -> None:
        failed = {}
        for name, send in chosen.items():
            try:
                send(found)
            except Exception as err:
                failed[name] = f"{type(err).__name__}: {err}"
                record.warning(f"{name} failed", url=found.candidate.url, why=failed[name])
            else:
                record.info(f"sent by {name}", url=found.candidate.url)
        if len(failed) == len(chosen):
            raise NotifyError(f"no notification got out: {failed}")

    return hook


def hooks_from_env(env: Mapping[str, str] | None = None) -> dict[str, Hook]:
    """``GENAI30_ALERT_FILE`` and ``GENAI30_ALERT_WEBHOOK`` switch on a file hook and a webhook; unset ones are left out."""
    env = os.environ if env is None else env
    hooks: dict[str, Hook] = {}
    if env.get("GENAI30_ALERT_FILE"):
        hooks["file"] = file_hook(env["GENAI30_ALERT_FILE"])
    if env.get("GENAI30_ALERT_WEBHOOK"):
        hooks["webhook"] = webhook_hook(env["GENAI30_ALERT_WEBHOOK"])
    return hooks
