"""Day 4: streaming chat over server-sent events (SSE).

An OpenAI-compatible server streams when the request carries ``"stream": true``. It then
answers with lines like ``data: {"choices": [{"delta": {"content": "Hel"}}]}`` and ends with
``data: [DONE]``. Standard library only; the transport is injectable so tests stay offline.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Callable, Iterable, Iterator

from .client import ChatClient, LLMError, Message, Transport

# (url, headers, payload) -> the raw lines of the SSE response, as they arrive
StreamTransport = Callable[[str, dict[str, str], dict], Iterable["str | bytes"]]


def iter_sse_text(lines: Iterable[str | bytes]) -> Iterator[str]:
    """Yield the text deltas found in SSE lines; stop at ``data: [DONE]``."""
    for raw in lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:"):  # blank separators, ": keep-alive" comments, "event:" lines
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            return
        try:
            chunk = json.loads(body)
        except json.JSONDecodeError as err:
            raise LLMError(f"bad stream chunk: {body[:100]}") from err
        if isinstance(chunk, dict) and chunk.get("error"):
            raise LLMError(f"stream error: {str(chunk['error'])[:200]}")
        try:
            text = chunk["choices"][0]["delta"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError):
            continue  # e.g. a final usage-only chunk whose "choices" list is empty
        if text:  # the first chunk usually carries only the role, and the last only a finish reason
            yield text


def http_stream_transport(url: str, headers: dict[str, str], payload: dict) -> Iterator[bytes]:
    """POST JSON with urllib and yield the response line by line while it is still arriving."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={**headers, "Accept": "text/event-stream"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            yield from response
    except urllib.error.HTTPError as err:
        raise LLMError(f"{url} returned HTTP {err.code}: {err.read().decode(errors='replace')[:300]}") from err
    except OSError as err:  # URLError, refused connections and timeouts, including mid-stream
        raise LLMError(f"stream from {url} failed: {err}") from err


def fake_stream_transport(chunks: Iterable[str]) -> StreamTransport:
    """A streaming transport that never touches the network: one SSE event per chunk, then [DONE]."""
    chunks = list(chunks)

    def transport(url: str, headers: dict[str, str], payload: dict) -> Iterator[str]:
        for text in chunks:
            yield "data: " + json.dumps({"choices": [{"delta": {"content": text}}]})
            yield ""  # events are separated by a blank line
        yield "data: [DONE]"

    return transport


class StreamingClient(ChatClient):
    """A ChatClient that can also stream. ``.chat`` and ``.ask`` work exactly as before."""

    def __init__(
        self,
        provider: str = "ollama",
        model: str | None = None,
        api_key: str | None = None,
        transport: Transport | None = None,
        stream_transport: StreamTransport | None = None,
    ) -> None:
        super().__init__(provider, model, api_key, transport)
        self.stream_transport = stream_transport or http_stream_transport

    def stream(self, messages: list[Message], **options: object) -> Iterator[str]:
        """Send the messages and yield the reply text piece by piece as it is generated."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "messages": messages, **options, "stream": True}
        url = f"{self.provider.base_url}/chat/completions"
        return iter_sse_text(self.stream_transport(url, headers, payload))
