"""Day 21: read the output and error files of a batch and join them back to the requests.

Result lines arrive in any order, so ``custom_id`` is the only safe link to what you sent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class Result:
    custom_id: str
    text: str | None = None
    error: str | None = None
    code: str | None = None
    status: int | None = None  # HTTP status; None when the request never got an answer
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    @property
    def retryable(self) -> bool:
        """Could the same request work next time? Expired or rate limited, yes; a bad request, no."""
        return not self.ok and (self.status is None or self.status in (408, 429) or self.status >= 500)


def _dict(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def parse_line(record: Mapping) -> Result:
    """One line of an output or error file."""
    custom_id = record.get("custom_id")
    if not isinstance(custom_id, str) or not custom_id:
        raise ValueError(f"result line has no custom_id: {str(record)[:120]}")
    response = _dict(record.get("response"))
    status, body = response.get("status_code"), _dict(response.get("body"))
    error = record.get("error") or body.get("error")
    if error or status != 200:
        detail = error if isinstance(error, Mapping) else {"message": error}
        code = detail.get("code") or detail.get("type")
        fallback = "no response" if status is None else f"HTTP {status}"
        return Result(custom_id, status=status, code=code, error=str(detail.get("message") or code or fallback))
    choices = body.get("choices")
    choice = _dict(choices[0]) if isinstance(choices, list) and choices else {}
    message, usage = _dict(choice.get("message")), _dict(body.get("usage"))
    billed = {"status": status, "finish_reason": choice.get("finish_reason"),
              "prompt_tokens": usage.get("prompt_tokens") or 0,
              "completion_tokens": usage.get("completion_tokens") or 0}
    text = message.get("content")
    if not isinstance(text, str):
        refusal = message.get("refusal")
        return Result(custom_id, code="refusal" if refusal else "no_text",
                      error=str(refusal or "the answer has no text"), **billed)
    return Result(custom_id, text=text, **billed)


@dataclass
class Report:
    results: list[Result]  # in the order the requests were sent
    missing: list[str]  # sent, but in no result file
    unknown: list[str]  # in a result file, but never sent

    @property
    def answered(self) -> list[Result]:
        return [result for result in self.results if result.ok]

    @property
    def failed(self) -> list[Result]:
        return [result for result in self.results if not result.ok]

    def format(self, show: int = 10) -> str:
        counts = {
            "requests": len(self.results) + len(self.missing),
            "answered": len(self.answered),
            "  truncated": sum(result.truncated for result in self.answered),
            "failed": len(self.failed),
            "  retryable": sum(result.retryable for result in self.failed),
            "missing": len(self.missing),
            "unknown": len(self.unknown),
            "prompt tok": sum(result.prompt_tokens for result in self.results),
            "output tok": sum(result.completion_tokens for result in self.results),
        }
        lines = [f"{name:<12}{value:>8}" for name, value in counts.items()]
        lines += [f"failed {r.custom_id} ({r.status or r.code or 'no response'}): {r.error}"
                  for r in self.failed[:show]]
        if len(self.failed) > show:
            lines.append(f"and {len(self.failed) - show} more failures")
        return "\n".join(lines)


def match(requests: Sequence[Mapping], records: Iterable[Mapping]) -> Report:
    """Join result lines to requests. Give older files first, so a retry can replace a failure."""
    sent = [request.get("custom_id") for request in requests]
    if not all(isinstance(custom_id, str) and custom_id for custom_id in sent):
        raise ValueError("every request needs a custom_id, are these the request files?")
    if len(set(sent)) != len(sent):
        raise ValueError("two requests share a custom_id, so their results cannot be told apart")
    found: dict[str, Result] = {}
    for record in records:
        result = parse_line(record)
        if result.custom_id not in found or not found[result.custom_id].ok:
            found[result.custom_id] = result
    return Report(results=[found[i] for i in sent if i in found],
                  missing=[i for i in sent if i not in found],
                  unknown=sorted(set(found) - set(sent)))


def retry_requests(requests: Sequence[Mapping], report: Report) -> list[Mapping]:
    """What is worth sending again. Only call this once the batch has finished, or you pay twice."""
    again = set(report.missing) | {result.custom_id for result in report.failed if result.retryable}
    return [request for request in requests if request["custom_id"] in again]
