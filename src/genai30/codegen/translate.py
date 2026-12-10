"""Day 14: ask a model to translate a Python program, and pull the code out of its reply.

The prompt is one stateless conversation. A failed attempt is answered with the reason (see harness.py), so the model
sees its own earlier reply and what was wrong with it. Pulling the code out is strict about what counts as code:
the last block labelled with the target language, else the last unlabelled block, else the whole reply if it has no
code fences at all. Anything else is "no code", which is sent back instead of being guessed at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from genai30.llm.client import ChatClient, Message

from .languages import Language

SYSTEM = (
    "You translate Python programs into {name}. The {name} program must print exactly what the Python program prints "
    "for the same input, and run much faster.\n"
    "- Reply with the complete program in one fenced code block labelled `{fence}`. Short notes after the block are fine.\n"
    "- {notes}\n"
    "- Read standard input the way the Python program does, and print only what it prints, in the same format.\n"
    "- Python integers never overflow, and its `//` and `%` round towards negative infinity. {name} integers have a "
    "fixed width and its division truncates towards zero. Choose types wide enough, and keep Python's results."
)
FENCE = re.compile(r"```[ \t]*([^\n`]*)\n(.*?)(?:```|\Z)", re.DOTALL)  # an unclosed last block still counts


class NoCode(ValueError):
    """The reply has no usable code."""


@dataclass(frozen=True)
class Translation:
    reply: str  # what the model said, kept so a retry can show it back
    code: str  # empty when no code could be found
    error: str = ""  # why there is no code


def build_messages(source: str, language: Language) -> list[Message]:
    system = SYSTEM.format(name=language.name, fence=language.fences[0], notes=language.notes)
    user = f"Translate this Python program to {language.name}.\n\n```python\n{source.strip()}\n```"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def extract_code(reply: str | None, language: Language) -> str:
    text = reply or ""
    blocks = [(label.strip().lower(), body) for label, body in FENCE.findall(text)]
    if not blocks:
        code = text.strip()
    else:
        labelled = [body for label, body in blocks if label in language.fences]
        plain = [body for label, body in blocks if not label]
        if not labelled and not plain:
            labels = ", ".join(sorted({label for label, _ in blocks}))
            raise NoCode(f"no {language.name} code block (found: {labels})")
        code = (labelled or plain)[-1].strip()
    if not code:
        raise NoCode("the code block is empty" if blocks else "the reply is empty")
    return code + "\n"


def translate(client: ChatClient, messages: list[Message], language: Language, **options: object) -> Translation:
    """One model call. Network and server errors (``LLMError``) are not caught: they say nothing about the model."""
    reply = client.chat(messages, **options) or ""
    try:
        return Translation(reply, extract_code(reply, language))
    except NoCode as problem:
        return Translation(reply, "", str(problem))
