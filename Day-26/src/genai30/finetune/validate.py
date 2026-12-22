"""Day 23: check a chat fine-tuning JSONL file before you pay to upload it. Standard library only.

One line is one example: ``{"messages": [{"role": "system", "content": "..."}, ...]}``. The model learns to
write the assistant messages. ``"weight": 0`` on an assistant message keeps it as context but out of the loss.
Tool calls and images are not checked. Token counts use Day 3's heuristic, so they are estimates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from ..llm.tokens import count_messages, heuristic_tokens

ROLES = ("system", "user", "assistant")
MESSAGE_KEYS = frozenset({"role", "content", "name", "weight"})
# Placeholders. Providers set these per model and change them, so pass your provider's current numbers.
MAX_TOKENS = 16_384
MIN_EXAMPLES = 10


@dataclass(frozen=True)
class Issue:
    line: int  # 1-based; 0 means the whole file
    level: str  # "error" or "warning"
    message: str


@dataclass
class Report:
    examples: int = 0  # non-blank lines
    valid: int = 0  # lines with no error
    tokens: int = 0  # estimated, valid examples only
    trained_tokens: int = 0  # the part of that in assistant messages that count towards the loss
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def cost(self, epochs: int, price_per_mtok: float) -> float:
        """Estimated training cost: trained tokens x epochs x your provider's price per million."""
        if epochs < 1 or price_per_mtok < 0:
            raise ValueError("epochs must be at least 1 and the price must not be negative")
        return self.trained_tokens * epochs * price_per_mtok / 1_000_000

    def format(self, limit: int = 20) -> str:
        lines = [f"{self.examples} examples, {self.valid} usable; {len(self.errors)} error(s), "
                 f"{len(self.warnings)} warning(s)",
                 f"about {self.tokens:,} tokens, {self.trained_tokens:,} of them trained on (estimate)"]
        shown = sorted(self.issues, key=lambda issue: (issue.level != "error", issue.line))
        for issue in shown[:limit]:
            where = f"line {issue.line}" if issue.line else "file"
            lines.append(f"  {issue.level:<7} {where}: {issue.message}")
        if len(shown) > limit:
            lines.append(f"  ... and {len(shown) - limit} more")
        return "\n".join(lines)


def _refuse(constant: str) -> float:
    raise ValueError(f"{constant} is not allowed in JSON")


def inspect_example(example: object, counter: Callable[[str], int] = heuristic_tokens,
                    max_tokens: int = MAX_TOKENS) -> tuple[list[str], list[str], int, int]:
    """Return (errors, warnings, tokens, trained_tokens) for one parsed line."""
    messages = example.get("messages") if isinstance(example, dict) else None
    if not isinstance(messages, list) or not messages:
        return ['needs a non-empty "messages" list'], [], 0, 0
    errors: list[str] = []
    warnings: list[str] = []
    for number, message in enumerate(messages, 1):
        if not isinstance(message, dict):
            errors.append(f"message {number}: not an object")
            continue
        role, content = message.get("role"), message.get("content")
        if role not in ROLES:
            errors.append(f"message {number}: role {role!r} is not one of {', '.join(ROLES)}")
        elif not isinstance(content, str) or not content.strip():
            errors.append(f"message {number} ({role}): content must be a non-empty string")
        if "weight" in message:
            weight = message["weight"]
            if role != "assistant" or type(weight) is not int or weight not in (0, 1):
                errors.append(f"message {number}: weight must be 0 or 1, and only on assistant messages")
        if set(message) - MESSAGE_KEYS:
            warnings.append(f"message {number}: unknown key(s) {sorted(set(message) - MESSAGE_KEYS)}")
    if errors:
        return errors, warnings, 0, 0
    roles = [message["role"] for message in messages]
    body = [role for role in roles if role != "system"]
    if "assistant" not in roles:
        errors.append("no assistant message, so there is nothing to learn")
    if "system" in roles[1:]:
        warnings.append("a system message that is not the first message")
    if body and body[0] != "user":
        warnings.append("the first turn after the system message is not from the user")
    if any(first == second for first, second in zip(body, body[1:])):
        warnings.append("two messages in a row from the same role")
    if roles[-1] != "assistant" and "assistant" in roles:
        warnings.append(f"ends with a {roles[-1]} message, which is never learned")
    trained = [m for m in messages if m["role"] == "assistant" and m.get("weight", 1) != 0]
    if "assistant" in roles and not trained:
        warnings.append("every assistant message has weight 0, so nothing is trained on")
    tokens = count_messages(messages, counter)
    if tokens > max_tokens:
        errors.append(f"about {tokens:,} tokens, over the {max_tokens:,} limit: shorten or split it")
    return errors, warnings, tokens, sum(counter(m["content"]) for m in trained)


def validate_lines(lines: Iterable[str], *, max_tokens: int = MAX_TOKENS, min_examples: int = MIN_EXAMPLES,
                   counter: Callable[[str], int] = heuristic_tokens) -> Report:
    """Check every line and collect the problems instead of stopping at the first."""
    if max_tokens < 1 or min_examples < 0:
        raise ValueError("max_tokens must be positive and min_examples must not be negative")
    report = Report()
    first_seen: dict[str, int] = {}
    for number, text in enumerate(lines, 1):
        if not text.strip():
            continue
        report.examples += 1
        try:
            example = json.loads(text, parse_constant=_refuse)
        except ValueError as err:
            report.issues.append(Issue(number, "error", f"not JSON ({getattr(err, 'msg', err)})"))
            continue
        errors, warnings, tokens, trained = inspect_example(example, counter, max_tokens)
        report.issues += [Issue(number, "error", message) for message in errors]
        report.issues += [Issue(number, "warning", message) for message in warnings]
        if errors:
            continue
        report.valid += 1
        report.tokens += tokens
        report.trained_tokens += trained
        key = json.dumps(example["messages"], sort_keys=True, ensure_ascii=False)
        if key in first_seen:
            report.issues.append(Issue(number, "warning", f"same messages as line {first_seen[key]}"))
        first_seen.setdefault(key, number)
    if report.valid < min_examples:
        report.issues.append(Issue(0, "error", f"{report.valid} usable example(s); at least {min_examples} needed"))
    return report


def validate_file(path: str | Path, **options: object) -> Report:
    """Like ``validate_lines`` for a file. It iterates the file: ``str.splitlines`` would also split on U+2028."""
    with open(path, encoding="utf-8-sig") as handle:
        return validate_lines(handle, **options)
