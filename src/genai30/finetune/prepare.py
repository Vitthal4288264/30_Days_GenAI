"""Day 23: turn plain records into chat fine-tuning examples. Standard library only."""

from __future__ import annotations

from typing import Iterable, Mapping


def build_examples(records: Iterable[Mapping], *, prompt: str, answer: str,
                   system: str | None = None) -> list[dict]:
    """One ``{"messages": [...]}`` example per record.

    ``prompt`` and ``answer`` are format strings filled from the record, for example
    ``prompt="How much is this?\\n\\n{text}"`` and ``answer="Price is ${price:.2f}"``.
    """
    examples = []
    for number, record in enumerate(records, 1):
        try:
            user, assistant = prompt.format_map(record), answer.format_map(record)
        except (KeyError, IndexError, ValueError, AttributeError) as err:
            raise ValueError(f"record {number}: cannot fill the template ({type(err).__name__}: {err})") from None
        messages = [{"role": "system", "content": system}] if system else []
        messages += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
        examples.append({"messages": messages})
    return examples
