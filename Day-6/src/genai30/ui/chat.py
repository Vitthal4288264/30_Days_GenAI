"""Day 6: a streaming chat UI with an editable system prompt.

Gradio's ``ChatInterface`` calls ``fn(message, history, *extra_inputs)``. When ``fn`` is a generator, every
value it yields *replaces* the reply shown so far, so it must yield the whole text so far, not just the new
piece. Everything here is plain Python on top of the Day 4 ``StreamingClient``; Gradio is imported lazily
inside ``build_app`` (the only function that needs it), so the logic can be tested without any UI library.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Iterator

from ..llm.client import LLMError, Message
from ..llm.stream import StreamingClient
from ..llm.tokens import trim_history

DEFAULT_SYSTEM = "You are a helpful assistant. Keep answers short and clear."


def _text(content: Any) -> str:
    """Plain text of a Gradio message body: a str, or a list of blocks like ``{"type": "text", "text": ...}``."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content["text"] if isinstance(content.get("text"), str) else ""  # file and image blocks have no text
    if isinstance(content, list):
        return "".join(_text(part) for part in content)
    return ""  # None, or the file tuples of the old format


def history_to_messages(history: Any) -> list[Message]:
    """Turn Gradio's history into chat messages, keeping only ``role`` and ``content`` of user and assistant turns.

    Accepts the messages format (a list of dicts) and the older format (a list of ``[user, bot]`` pairs). The system
    prompt is never part of Gradio's history; ``build_messages`` adds it fresh on every turn.
    """
    messages: list[Message] = []
    for item in history or []:
        if isinstance(item, dict):
            turns = [(item.get("role"), item.get("content"))]
        else:
            user, bot = item  # either side of a pair can be None while a reply is still pending
            turns = [("user", user), ("assistant", bot)]
        for role, content in turns:
            text = _text(content)
            if role in ("user", "assistant") and text:
                messages.append({"role": role, "content": text})
    return messages


def build_messages(
    message: str, history: Any, system: str | None = DEFAULT_SYSTEM, max_input_tokens: int | None = None
) -> list[Message]:
    """System prompt (skipped when blank), then the history, then the new message; optionally trimmed to a budget."""
    messages: list[Message] = []
    if system and system.strip():
        messages.append({"role": "system", "content": system.strip()})
    messages += history_to_messages(history)
    messages.append({"role": "user", "content": message})
    return trim_history(messages, max_input_tokens) if max_input_tokens else messages


def stream_chat(
    client: StreamingClient,
    message: str,
    history: Any,
    system: str | None = DEFAULT_SYSTEM,
    max_input_tokens: int | None = None,
    **options: object,
) -> Iterator[str]:
    """Yield the reply so far after every streamed piece. Problems become text in the chat, not exceptions."""
    if not message or not message.strip():
        yield "Please type a message."
        return
    try:
        messages = build_messages(message, history, system, max_input_tokens)
    except ValueError as err:  # the newest message alone is bigger than max_input_tokens
        yield f"[error] {err}"
        return
    reply = ""
    try:
        for piece in client.stream(messages, **options):
            reply += piece
            yield reply
    except LLMError as err:  # keep whatever arrived before the failure and show the error under it
        yield f"{reply}\n\n[error] {err}" if reply else f"[error] {err}"
        return
    if not reply:
        yield "[the model sent an empty reply]"


def make_chat_fn(
    client: StreamingClient, max_input_tokens: int | None = None, **options: object
) -> Callable[..., Iterator[str]]:
    """Bind a client and its settings into the ``fn(message, history, system)`` shape ChatInterface expects."""

    def chat(message: str, history: Any, system: str | None = DEFAULT_SYSTEM) -> Iterator[str]:
        yield from stream_chat(client, message, history, system, max_input_tokens, **options)

    return chat


def build_app(
    client: StreamingClient,
    system: str = DEFAULT_SYSTEM,
    title: str = "Day 6: streaming chat",
    max_input_tokens: int | None = None,
    **options: object,
) -> Any:
    """Build (but do not launch) a Gradio chat app whose system prompt can be edited while chatting."""
    try:
        import gradio as gr  # imported here so the rest of the module works without Gradio
    except ImportError as err:
        raise ImportError("the chat UI needs Gradio: pip install gradio") from err
    prompt_box = gr.Textbox(value=system, label="System prompt", lines=3)
    extra = {"type": "messages"} if "type" in inspect.signature(gr.ChatInterface).parameters else {}  # Gradio 5 asks, 6 only has this format
    return gr.ChatInterface(
        make_chat_fn(client, max_input_tokens, **options),
        additional_inputs=[prompt_box],
        additional_inputs_accordion=gr.Accordion("System prompt", open=True),
        title=title,
        **extra,
    )
