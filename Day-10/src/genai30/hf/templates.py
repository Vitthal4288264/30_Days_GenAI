"""Day 10: chat templates and special tokens, written out by hand.

A chat model never sees a list of messages. Before it runs, the messages are flattened into one string with
control tokens that mark who is speaking, and each model family expects its own layout. This module writes four
common layouts down as data (ChatML, Llama 3, Mistral-instruct and Gemma style), so they can be rendered,
validated and taken apart without downloading anything.

They are simplified from public model documentation. Real checkpoints differ in small ways (whitespace, default
system prompts), so for one particular model use its own template: ``hf_render`` in ``compare.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .qa import HFError

ROLES = ("system", "user", "assistant")


class TemplateError(HFError):
    """The messages cannot be rendered in this format."""


@dataclass(frozen=True)
class ChatFormat:
    name: str
    bos: str  # written once, at the very start
    turns: Mapping[str, tuple[str, str]]  # role -> (text before the content, text after it)
    generation_prompt: str  # what the model is given so that it carries on as the assistant
    specials: tuple[str, ...]  # the control tokens of this format
    fold_system: bool = False  # no system role: the system text goes in front of the first user message
    alternate: bool = False  # turns must alternate user, assistant, user, ...


FORMATS = {
    f.name: f
    for f in (
        ChatFormat("chatml", "", {r: (f"<|im_start|>{r}\n", "<|im_end|>\n") for r in ROLES},
                   "<|im_start|>assistant\n", ("<|im_start|>", "<|im_end|>")),
        ChatFormat("llama3", "<|begin_of_text|>",
                   {r: (f"<|start_header_id|>{r}<|end_header_id|>\n\n", "<|eot_id|>") for r in ROLES},
                   "<|start_header_id|>assistant<|end_header_id|>\n\n",
                   ("<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>")),
        ChatFormat("mistral", "<s>", {"user": ("[INST] ", " [/INST]"), "assistant": ("", "</s>")}, "",
                   ("<s>", "</s>", "[INST]", "[/INST]"), fold_system=True, alternate=True),
        ChatFormat("gemma", "<bos>",
                   {"user": ("<start_of_turn>user\n", "<end_of_turn>\n"),
                    "assistant": ("<start_of_turn>model\n", "<end_of_turn>\n")},
                   "<start_of_turn>model\n", ("<bos>", "<start_of_turn>", "<end_of_turn>"),
                   fold_system=True, alternate=True),
    )
}


@dataclass(frozen=True)
class Piece:
    text: str
    special: bool


def get_format(fmt: str | ChatFormat) -> ChatFormat:
    if isinstance(fmt, ChatFormat):
        return fmt
    if fmt not in FORMATS:
        raise TemplateError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}")
    return FORMATS[fmt]


def split_specials(text: str, tokens: Sequence[str]) -> list[Piece]:
    """Cut ``text`` into plain and special pieces. The longest token wins where two start at the same place."""
    tokens = sorted({t for t in tokens if t}, key=len, reverse=True)
    if not tokens:
        return [Piece(text, False)] if text else []
    pieces, last = [], 0
    for match in re.finditer("|".join(re.escape(t) for t in tokens), text):
        if match.start() > last:
            pieces.append(Piece(text[last:match.start()], False))
        pieces.append(Piece(match.group(), True))
        last = match.end()
    return pieces + [Piece(text[last:], False)] if last < len(text) else pieces


def find_specials(text: str, tokens: Sequence[str]) -> list[str]:
    return [piece.text for piece in split_specials(text, tokens) if piece.special]


def explain(text: str, tokens: Sequence[str]) -> str:
    """One line per piece, special tokens marked, and ``repr`` makes spaces and newlines visible."""
    return "\n".join(f"{'special' if p.special else 'text':<8}{p.text!r}" for p in split_specials(text, tokens))


def guess_formats(text: str) -> list[str]:
    """The built-in formats whose control tokens appear most often in ``text`` (none if there are none)."""
    scores = {name: len(set(find_specials(text, f.specials))) for name, f in FORMATS.items()}
    best = max(scores.values())
    return [name for name, score in scores.items() if score == best] if best else []


def prepare(messages: Sequence[Mapping[str, Any]], fmt: ChatFormat) -> list[tuple[str, str]]:
    """Check ``messages`` and return ``(role, content)`` pairs, with the system text folded in when needed."""
    if not messages:
        raise TemplateError("there are no messages")
    turns = []
    for i, message in enumerate(messages):
        role = message.get("role") if isinstance(message, Mapping) else None
        content = message.get("content") if isinstance(message, Mapping) else None
        if role not in ROLES:
            raise TemplateError(f"message {i}: the role must be one of {', '.join(ROLES)}, not {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise TemplateError(f"message {i}: the content must be a non-empty string")
        if role == "system" and i > 0:
            raise TemplateError(f"message {i}: a system message can only come first")
        turns.append((role, content))
    if turns[0][0] == "system" and fmt.fold_system:
        (_, system), rest = turns[0], turns[1:]
        if not rest or rest[0][0] != "user":
            raise TemplateError(f"{fmt.name} has no system role, so the system message needs a user message after it")
        turns = [("user", f"{system}\n\n{rest[0][1]}"), *rest[1:]]
    if fmt.alternate:
        chat = [role for role, _ in turns if role != "system"]
        if any(role != ("user", "assistant")[i % 2] for i, role in enumerate(chat)):
            raise TemplateError(f"{fmt.name} needs the turns to alternate user, assistant, ..., starting with user")
    return turns


def render(messages: Sequence[Mapping[str, Any]], fmt: str | ChatFormat = "chatml",
           add_generation_prompt: bool = True, allow_special_text: bool = False) -> str:
    """The prompt string for ``messages``. By default text that spells a control token is refused: a tokenizer
    may read it as the real token, which lets a user message close its own turn and start a new one."""
    fmt = get_format(fmt)
    turns = prepare(messages, fmt)
    if add_generation_prompt and turns[-1][0] == "assistant":
        raise TemplateError("the last message is from the assistant already: use add_generation_prompt=False")
    if not allow_special_text:
        for message in messages:  # the originals, so a folded system message is still called a system message
            if found := sorted(set(find_specials(message["content"], fmt.specials))):
                raise TemplateError(f"the {message['role']} text contains control tokens {found}; "
                                    "pass allow_special_text=True")
    parts = [fmt.bos]
    for role, content in turns:
        before, after = fmt.turns[role]
        parts += [before, content, after]
    if add_generation_prompt:
        parts.append(fmt.generation_prompt)
    return "".join(parts)
