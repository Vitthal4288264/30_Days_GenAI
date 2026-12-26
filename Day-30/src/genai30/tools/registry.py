"""Day 7, part 2: the tool registry and the tool-calling loop.

A model cannot run Python. It can only ask: it replies with ``tool_calls``, we run them, send each result back
as a ``tool`` message and repeat until it answers in text. Works with any Day 1 ``ChatClient``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from ..llm.client import ChatClient, LLMError, Transport
from .schema import check_value, function_schema


class ToolRegistry:
    def __init__(self, *functions: Callable) -> None:
        self.tools: dict[str, tuple[Callable, dict]] = {}  # name -> (function, its schema)
        for function in functions:
            self.register(function)

    def register(self, function: Callable | None = None, *, name: str | None = None, description: str | None = None):
        """Use as ``@registry.register`` or ``@registry.register(name=...)``; the function is returned unchanged."""

        def add(target: Callable) -> Callable:
            spec = function_schema(target, name, description)
            if spec["name"] in self.tools:
                raise ValueError(f"duplicate tool '{spec['name']}'")
            self.tools[spec["name"]] = (target, spec)
            return target

        return add if function is None else add(function)

    def schemas(self) -> list[dict]:
        """The ``tools`` list of a chat request."""
        return [{"type": "function", "function": spec} for _, spec in self.tools.values()]

    def execute(self, name: str, arguments: str | dict | None = None) -> tuple[bool, str]:
        """Run one tool and return ``(ok, text)``. Failures become text so the model can correct itself."""
        if name not in self.tools:
            return False, json.dumps({"error": f"unknown tool '{name}', choose from {sorted(self.tools)}"})
        function, spec = self.tools[name]
        try:
            kwargs = _arguments(spec["parameters"], arguments)
        except ValueError as err:  # includes bad JSON
            return False, json.dumps({"error": f"bad arguments for {name}: {err}"})
        try:
            result = function(**kwargs)
            return True, result if isinstance(result, str) else json.dumps(result, default=str)
        except Exception as err:  # a failing tool is information for the model, not a crash
            return False, json.dumps({"error": f"{name} failed: {type(err).__name__}: {err}"})


def _arguments(parameters: dict, raw: str | dict | None) -> dict:
    """Decode and check the model's arguments (a JSON string; some servers send an object)."""
    if isinstance(raw, str):
        raw = json.loads(raw) if raw.strip() else {}
    data = {} if raw is None else raw
    if not isinstance(data, dict):
        raise ValueError("arguments must be a JSON object")
    properties, required = parameters["properties"], parameters["required"]
    data = {k: v for k, v in data.items() if v is not None or k in required}  # null means "use the default"
    unknown = sorted(set(data) - set(properties))
    missing = [key for key in required if key not in data]
    if unknown or missing:
        raise ValueError(f"unknown arguments {unknown}, missing arguments {missing}")
    for key, value in data.items():
        if value is None:  # only a required argument can still be null here
            raise ValueError(f"{key} must not be null")
        check_value(value, properties[key], key)
    return data


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: str | dict | None
    result: str
    ok: bool


@dataclass(frozen=True)
class ToolRun:
    answer: str
    messages: list[dict]  # the whole conversation, including tool requests and results
    calls: list[ToolCall]
    rounds: int  # number of model requests


def request_message(client: ChatClient, messages: list[dict], **options: object) -> dict:
    """Like ``client.chat``, but return the whole assistant message, which may carry ``tool_calls``."""
    headers = {"Content-Type": "application/json"}
    if client.api_key:
        headers["Authorization"] = f"Bearer {client.api_key}"
    payload = {"model": client.model, "messages": messages, **options}
    data = client.transport(f"{client.provider.base_url}/chat/completions", headers, payload)
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as err:
        raise LLMError(f"unexpected response shape: {str(data)[:200]}") from err
    if not isinstance(message, dict):
        raise LLMError(f"unexpected response shape: {str(data)[:200]}")
    return message


def run_tools(
    client: ChatClient, messages: list[dict], registry: ToolRegistry, max_rounds: int = 5, **options: object
) -> ToolRun:
    """Ask the model, run every tool it requests, send the results back, and repeat until it answers in text."""
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")
    history, calls = list(messages), []
    offered = {"tools": registry.schemas()} if registry.tools else {}
    for round_number in range(1, max_rounds + 1):
        reply = request_message(client, list(history), **offered, **options)
        requested = reply.get("tool_calls")
        if not requested:
            answer = reply.get("content") or ""
            history.append({"role": "assistant", "content": answer})
            return ToolRun(answer, history, calls, round_number)
        if round_number == max_rounds:
            break  # do not run tools whose results could never be sent back
        try:  # read every request before running any of them
            parsed = [(c["id"], c["function"]["name"], c["function"].get("arguments")) for c in requested]
        except (KeyError, TypeError, AttributeError) as err:
            raise LLMError(f"malformed tool call: {str(requested)[:200]}") from err
        history.append({"role": "assistant", "content": reply.get("content"), "tool_calls": requested})
        for call_id, name, arguments in parsed:  # every requested call needs its own answer
            ok, result = registry.execute(name, arguments)
            calls.append(ToolCall(name, arguments, result, ok))
            history.append({"role": "tool", "tool_call_id": call_id, "content": result})
    raise LLMError(f"the model was still calling tools after {max_rounds} requests")


def tool_call(name: str, arguments: dict | str, call_id: str) -> dict:
    """One entry of ``tool_calls`` in the OpenAI shape, where arguments travel as a JSON string."""
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": text}}


def fake_tool_transport(*replies: str | list[dict]) -> Transport:
    """A scripted offline model: each request gets the next reply, either text or a list of tool calls.
    The payloads it received are kept in ``.seen``.
    """
    queue, seen = list(replies), []

    def transport(url: str, headers: dict[str, str], payload: dict) -> dict:
        seen.append(payload)
        if not queue:
            raise LLMError("the fake model has no replies left")
        reply = queue.pop(0)
        body = {"content": reply} if isinstance(reply, str) else {"content": None, "tool_calls": reply}
        return {"choices": [{"message": {"role": "assistant", **body}}]}

    transport.seen = seen
    return transport
