"""Day 23: wait for a fine-tuning job to finish. Standard library only.

The network call, the sleep and the clock are all passed in, so tests run offline and instantly.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Mapping

ACTIVE = frozenset({"validating_files", "queued", "running"})
FINISHED = frozenset({"succeeded", "failed", "cancelled"})
Fetch = Callable[[str], Mapping]  # job id -> the job object as a dict


class JobError(RuntimeError):
    """The job cannot be followed any more: a bad id or key, an odd reply, or too many failed polls."""


class TransientError(JobError):
    """One poll failed but the next may work: rate limit, server error, no network."""


@dataclass(frozen=True)
class JobState:
    id: str
    status: str
    model: str | None = None
    fine_tuned_model: str | None = None
    trained_tokens: int | None = None
    error: str | None = None

    @property
    def finished(self) -> bool:
        return self.status in FINISHED

    @property
    def succeeded(self) -> bool:
        return self.status == "succeeded"


def parse_job(data: object) -> JobState:
    """Read the fields every provider with a ``/fine_tuning/jobs`` endpoint sends. A new status is not an error."""
    if not isinstance(data, Mapping) or not isinstance(data.get("id"), str) or not isinstance(data.get("status"), str):
        raise JobError(f"not a fine-tuning job object: {str(data)[:200]}")
    error = data.get("error")
    if isinstance(error, Mapping):
        error = (error.get("message") or error.get("code") or json.dumps(error)) if error else None
    tokens = data.get("trained_tokens")
    return JobState(
        id=data["id"], status=data["status"],
        model=data["model"] if isinstance(data.get("model"), str) else None,
        fine_tuned_model=data["fine_tuned_model"] if isinstance(data.get("fine_tuned_model"), str) else None,
        trained_tokens=tokens if type(tokens) is int else None,
        error=str(error) if error else None)


def http_fetcher(base_url: str, api_key: str | None = None, timeout: float = 30.0) -> Fetch:
    """GET ``<base_url>/fine_tuning/jobs/<id>`` with urllib. Rate limits, 5xx and network errors are transient."""
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def fetch(job_id: str) -> Mapping:
        url = f"{base_url.rstrip('/')}/fine_tuning/jobs/{urllib.parse.quote(job_id, safe='')}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            kind = TransientError if err.code in (408, 429) or err.code >= 500 else JobError
            raise kind(f"{url} returned HTTP {err.code}: {err.read().decode(errors='replace')[:300]}") from err
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as err:
            raise TransientError(f"could not read {url}: {getattr(err, 'reason', err)}") from err

    return fetch


def wait(job_id: str, fetch: Fetch, *, interval: float = 10.0, max_interval: float = 120.0, backoff: float = 1.5,
         timeout: float | None = 6 * 3600.0, max_errors: int = 5,
         on_update: Callable[[JobState], None] | None = None,
         sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> JobState:
    """Poll until the job succeeds, fails or is cancelled, and return its last state.

    The pause starts at ``interval``, grows by ``backoff`` while the status stays the same, is capped at
    ``max_interval`` and starts over when the status changes. ``on_update`` gets each new status once.
    A failed or cancelled job is returned, not raised: look at ``state.status``. Giving up raises
    ``JobError``, and the job keeps running on the provider.
    """
    if interval <= 0 or max_interval < interval or backoff < 1 or max_errors < 0 or (timeout is not None and timeout <= 0):
        raise ValueError("need interval > 0, max_interval >= interval, backoff >= 1, max_errors >= 0, timeout > 0")
    start, delay, errors, last = clock(), interval, 0, None
    while True:
        try:
            state = parse_job(fetch(job_id))
        except TransientError as err:
            errors += 1
            if errors > max_errors:
                raise JobError(f"gave up after {errors} failed polls, the last: {err}") from err
        else:
            if state.id != job_id:
                raise JobError(f"asked for {job_id} but the reply is for {state.id}")
            errors = 0
            if state.status != last:
                last, delay = state.status, interval
                if on_update:
                    on_update(state)
            if state.finished:
                return state
        remaining = None if timeout is None else timeout - (clock() - start)
        if remaining is not None and remaining <= 0:
            raise JobError(f"stopped waiting after {timeout:.0f}s with the job still {last or 'unknown'}; "
                           "it keeps running on the provider")
        sleep(delay if remaining is None else min(delay, remaining))
        delay = min(delay * backoff, max_interval)


def format_state(state: JobState) -> str:
    parts = [f"{state.id}: {state.status}"]
    if state.model:
        parts.append(f"base {state.model}")
    if state.fine_tuned_model:
        parts.append(f"-> {state.fine_tuned_model}")
    if state.trained_tokens is not None:
        parts.append(f"{state.trained_tokens:,} tokens trained")
    if state.error:
        parts.append(f"error: {state.error}")
    return ", ".join(parts)
