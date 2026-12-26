"""Ask a chat model for a Pydantic model, and when the reply does not validate, show it the errors and ask again."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from ..llm.client import LLMError

M = TypeVar("M", bound=BaseModel)

RETRY = ("Your last reply was not accepted:\n{problems}\n"
         "Reply again with one corrected JSON object and nothing else.")
MAX_PROBLEMS = 8
MAX_ECHO = 60


@dataclass(frozen=True)
class Attempt:
    reply: str
    problems: str | None  # None when the reply was accepted


@dataclass(frozen=True)
class Parsed(Generic[M]):
    value: M
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def retries(self) -> int:
        return len(self.attempts) - 1


class StructuredOutputError(RuntimeError):
    """No attempt validated; ``attempts`` holds every reply and what was wrong with it."""

    def __init__(self, message: str, attempts: list[Attempt]) -> None:
        super().__init__(message)
        self.attempts = attempts


def extract_json(text: str) -> str:
    """The first JSON object or array in ``text``, skipping prose and code fences; the text itself if there is none."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char in "{[":
            try:
                _, end = decoder.raw_decode(text, start)
            except json.JSONDecodeError:
                continue
            return text[start:end]
    return text


def _echo(value: object) -> str:
    text = json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= MAX_ECHO else text[: MAX_ECHO - 3] + "..."


def format_errors(err: ValidationError) -> str:
    """One line per problem, with the path to the field: the text that goes back to the model."""
    lines = []
    for item in err.errors(include_url=False):
        message = item["msg"].removeprefix("Value error, ")
        if item["type"] == "json_invalid":
            lines.append(f"- (whole reply): not valid JSON ({item['ctx']['error']})")
        elif not item["loc"]:  # a rule about the whole object: the input is the whole reply, too long to repeat
            lines.append(f"- (whole reply): {message}")
        else:
            lines.append(f"- {'.'.join(str(part) for part in item['loc'])}: {message} (you sent {_echo(item['input'])})")
    if len(lines) > MAX_PROBLEMS:
        lines = lines[:MAX_PROBLEMS] + [f"- ... and {len(lines) - MAX_PROBLEMS} more"]
    return "\n".join(lines)


def system_prompt(model: type[BaseModel], system: str | None = None) -> str:
    schema = json.dumps(model.model_json_schema(), separators=(",", ":"))
    rule = f"Reply with one JSON object that matches this JSON Schema, and nothing else:\n{schema}"
    return f"{system}\n\n{rule}" if system else rule


def ask_structured(client, model: type[M], user: str, *, system: str | None = None, context: dict | None = None,
                   retries: int = 2, **options: object) -> Parsed[M]:
    """Call ``client.chat`` until the reply validates as ``model``; at most ``retries`` extra calls.

    ``context`` reaches the validators. An ``LLMError`` (network, key, server) is not a bad answer and is not retried.
    """
    messages = [{"role": "system", "content": system_prompt(model, system)}, {"role": "user", "content": user}]
    attempts: list[Attempt] = []
    for _ in range(max(retries, 0) + 1):
        reply = client.chat(messages, **options)
        try:
            value = model.model_validate_json(extract_json(reply), context=context)
        except ValidationError as err:
            problems = format_errors(err)
            attempts.append(Attempt(reply, problems))
            messages = [*messages, {"role": "assistant", "content": reply},
                        {"role": "user", "content": RETRY.format(problems=problems)}]
        else:
            return Parsed(value, [*attempts, Attempt(reply, None)])
    raise StructuredOutputError(f"no valid {model.__name__} after {len(attempts)} attempt(s):\n{attempts[-1].problems}",
                                attempts)


class ScriptedTransport:
    """A transport that returns the given replies in order and keeps a copy of every request, for tests and demos."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    def __call__(self, url: str, headers: dict[str, str], payload: dict) -> dict:
        self.calls.append(copy.deepcopy(payload))
        if not self.replies:
            raise LLMError("scripted transport has no replies left")
        return {"choices": [{"message": {"role": "assistant", "content": self.replies.pop(0)}}]}
