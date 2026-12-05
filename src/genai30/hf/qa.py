"""Day 9: extractive question answering without a pipeline.

Transformers 5 dropped the ``question-answering`` pipeline, so this does its job: score every token as a start and
as an end of the answer, take the best valid span, and map the tokens back to characters of the context.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence


class HFError(Exception):
    """A model could not be loaded, or the input was unusable."""


@dataclass(frozen=True)
class Answer:
    text: str
    score: float
    start: int
    end: int


def require(*texts: str) -> None:
    if not texts or not all(text.strip() for text in texts):
        raise HFError("the input text is empty")


def trim(source: str, start: int, end: int) -> tuple[str, int, int]:
    """Cut ``source[start:end]`` and move the offsets past surrounding spaces (some tokenizers include them)."""
    piece = source[start:end]
    start += len(piece) - len(piece.lstrip())
    return piece.strip(), start, start + len(piece.strip())


def best_span(
    start_logits: Sequence[float], end_logits: Sequence[float], allowed: Sequence[bool], max_tokens: int = 30
) -> tuple[int, int, float, float]:
    """Best allowed ``(start, end)`` with ``start <= end < start + max_tokens``, its logit sum and probability."""
    positions = [i for i, ok in enumerate(allowed) if ok]
    if not positions or max_tokens < 1:
        raise HFError("there are no context tokens to choose an answer from")
    spans = ((s, e) for s in positions for e in range(s, min(s + max_tokens, len(allowed))) if allowed[e])
    start, end = max(spans, key=lambda span: start_logits[span[0]] + end_logits[span[1]])
    probability = 1.0
    for logits, chosen in ((start_logits, start), (end_logits, end)):  # softmax over the allowed positions only
        top = max(logits[i] for i in positions)
        probability *= math.exp(logits[chosen] - top) / sum(math.exp(logits[i] - top) for i in positions)
    return start, end, start_logits[start] + end_logits[end], probability


class ExtractiveQA:
    """``qa(question=..., context=...)``. A context longer than the model allows is read in overlapping windows."""

    def __init__(self, tokenizer: Any, model: Any, max_length: int = 384, stride: int = 128) -> None:
        if not tokenizer.is_fast:
            raise HFError("question answering needs a fast tokenizer, to map tokens back to characters")
        self.tokenizer, self.model, self.stride = tokenizer, model, stride
        self.max_length = min(max_length, tokenizer.model_max_length)

    def __call__(self, question: str, context: str) -> dict:
        import torch

        asked = len(self.tokenizer(question, add_special_tokens=False)["input_ids"])
        room = self.max_length - asked - self.tokenizer.num_special_tokens_to_add(pair=True)
        if room < 2:
            raise HFError("the question is too long for this model")
        batch = self.tokenizer(
            question, context, truncation="only_second", max_length=self.max_length, padding=True,
            stride=min(self.stride, room // 2), return_overflowing_tokens=True, return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = batch.pop("offset_mapping").tolist()
        batch.pop("overflow_to_sample_mapping", None)
        with torch.no_grad():
            output = self.model(**batch)
        spans = []
        for w, (starts, ends) in enumerate(zip(output.start_logits.tolist(), output.end_logits.tolist())):
            in_context = [part == 1 for part in batch.sequence_ids(w)]  # not the question, specials or padding
            s, e, logit, probability = best_span(starts, ends, in_context)
            spans.append((logit, probability, offsets[w][s][0], offsets[w][e][1]))
        _, probability, first, last = max(spans)  # windows compete on logits, which share one scale
        text, first, last = trim(context, first, last)
        return {"answer": text, "score": probability, "start": first, "end": last}


def answer_question(qa: Callable, question: str, context: str, min_score: float = 0.0) -> Answer | None:
    """The answer quoted from ``context``, or None when it is empty or scores below ``min_score``."""
    require(question, context)
    r = qa(question=question, context=context)
    if not r["answer"].strip() or float(r["score"]) < min_score:
        return None
    return Answer(r["answer"], float(r["score"]), int(r["start"]), int(r["end"]))
