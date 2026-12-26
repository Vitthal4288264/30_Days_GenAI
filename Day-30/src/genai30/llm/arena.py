"""Day 5: a multi-model arena.

Send one prompt to several models and compare the answers and timings side by side, then let
two models talk to each other. Standard library only. Every model is a Day 1 ``ChatClient``,
real or built on a fake transport, so all of this can be tested without the network.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Mapping

from .client import ChatClient, LLMError, Message, Transport
from .tokens import heuristic_tokens


@dataclass(frozen=True)
class Result:
    label: str
    model: str
    answer: str
    seconds: float
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def clients_from_specs(specs: Iterable[str], transports: Mapping[str, Transport] | None = None) -> dict[str, ChatClient]:
    """Build clients from ``"provider"`` or ``"provider:model"`` strings; the spec is the label.

    Only the first colon splits, so ``ollama:llama3.2:1b`` means provider ollama, model ``llama3.2:1b``.
    """
    clients: dict[str, ChatClient] = {}
    for spec in specs:
        if spec in clients:
            raise ValueError(f"duplicate model '{spec}'")
        provider, _, model = spec.partition(":")
        clients[spec] = ChatClient(provider, model or None, transport=(transports or {}).get(spec))
    return clients


def _ask_one(label: str, client: ChatClient, prompt: str, system: str | None, clock: Callable[[], float], options: dict) -> Result:
    start = clock()
    try:
        answer = client.ask(prompt, system=system, **options) or ""  # some servers send content: null
    except (LLMError, OSError) as err:  # one model failing must not wipe out the comparison
        return Result(label, client.model, "", clock() - start, str(err))
    return Result(label, client.model, answer, clock() - start)


def run_arena(
    prompt: str,
    clients: Mapping[str, ChatClient],
    system: str | None = None,
    *,
    parallel: bool = True,
    clock: Callable[[], float] = time.perf_counter,
    **options: object,
) -> list[Result]:
    """Ask every client the same question. Results follow the order of ``clients``.

    Calls wait on the network, so threads run them at the same time and the total wait is the
    slowest model, not the sum. ``seconds`` is each call's own wall-clock time, request to reply.
    """
    if not clients:
        raise ValueError("no models to compare")
    jobs = [(label, client, prompt, system, clock, options) for label, client in clients.items()]
    if not parallel:
        return [_ask_one(*job) for job in jobs]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(_ask_one, *job) for job in jobs]
        return [future.result() for future in futures]


def fastest(results: Iterable[Result]) -> Result | None:
    """The quickest successful result, or None when every model failed."""
    return min((r for r in results if r.ok), key=lambda r: r.seconds, default=None)


def format_table(results: list[Result], max_answer: int = 50) -> str:
    """A plain-text table: label, seconds, estimated answer tokens, and the first line of each answer."""
    rows = [("Model", "Seconds", "Tokens~", "Answer")]
    for r in results:
        text = " ".join((r.answer if r.ok else f"ERROR: {r.error}").split())  # collapse to one line
        if len(text) > max_answer:
            text = text[: max_answer - 3] + "..."
        rows.append((r.label, f"{r.seconds:.2f}", str(heuristic_tokens(r.answer)) if r.ok else "-", text))
    widths = [max(len(row[i]) for row in rows) for i in range(4)]

    def line(row: tuple[str, ...]) -> str:
        cells = [row[0].ljust(widths[0]), row[1].rjust(widths[1]), row[2].rjust(widths[2]), row[3]]
        return "  ".join(cells).rstrip()

    lines = [line(rows[0]), "  ".join("-" * w for w in widths)] + [line(row) for row in rows[1:]]
    best = fastest(results)
    if best:
        lines.append(f"fastest: {best.label} ({best.seconds:.2f}s)")
    return "\n".join(lines)


@dataclass(frozen=True)
class Speaker:
    label: str
    client: ChatClient
    system: str | None = None


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str


def perspective(history: Iterable[Turn], me: str, system: str | None = None) -> list[Message]:
    """The chat one side sees: its own earlier lines are 'assistant', everything else is 'user'."""
    messages: list[Message] = [{"role": "system", "content": system}] if system else []
    messages += [{"role": "assistant" if t.speaker == me else "user", "content": t.text} for t in history]
    return messages


def converse(first: Speaker, second: Speaker, opening: str, turns: int = 4, **options: object) -> Iterator[Turn]:
    """Let two models talk. ``first`` opens with the fixed line ``opening`` (no model call), then the
    sides alternate for ``turns`` model replies. Each turn is yielded as soon as it exists, so a caller
    can print it or stop early; an LLMError from either side ends the conversation.
    """
    if first.label == second.label:
        raise ValueError("the two speakers need different labels")
    history = [Turn(first.label, opening)]
    yield history[0]
    sides = (second, first)
    for i in range(turns):
        side = sides[i % 2]
        reply = side.client.chat(perspective(history, side.label, side.system), **options) or ""
        history.append(Turn(side.label, reply.strip()))
        yield history[-1]


def format_transcript(turns: Iterable[Turn]) -> str:
    return "\n\n".join(f"{t.speaker}: {t.text}" for t in turns)
