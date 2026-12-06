"""Day 10: compare how tokenizers split the same text.

Three toy tokenizers (characters, words, UTF-8 bytes) and a small byte-pair-encoding trainer run offline.
Real Hugging Face tokenizers plug into the same comparison; ``transformers`` is imported only when one is loaded.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .qa import HFError, require

Tokenizer = Callable[[str], list[str]]
INSTALL = "real tokenizers and chat templates need: pip install -e .[templates]"
WORD_START = "▁"  # the "lower one eighth block" that SentencePiece writes in front of a word


def char_tokens(text: str) -> list[str]:
    return list(text)


def byte_tokens(text: str) -> list[str]:
    """What a byte-level tokenizer starts from: one piece per UTF-8 byte, so non-English text costs more."""
    return [f"<0x{b:02X}>" for b in text.encode("utf-8")]


def word_tokens(text: str) -> list[str]:
    """Words and single punctuation marks (marks such as vowel signs stay inside the word)."""
    tokens, word = [], ""
    for ch in text:
        if ch.isspace() or unicodedata.category(ch).startswith("P"):
            if word:
                tokens.append(word)
            word = ""
            if not ch.isspace():
                tokens.append(ch)
        else:
            word += ch
    return tokens + [word] if word else tokens


def _merge(symbols: list[str], pair: tuple[str, str]) -> list[str]:
    out, i = [], 0
    while i < len(symbols):
        if symbols[i:i + 2] == list(pair):
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


def train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]:
    """Learn merges: repeatedly join the most frequent neighbouring pair. A pair seen only once is not worth a merge."""
    counts = Counter(WORD_START + word for word in corpus.split())
    words = {word: list(word) for word in counts}
    merges: list[tuple[str, str]] = []
    while len(merges) < num_merges:
        pairs: Counter = Counter()
        for word, symbols in words.items():
            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += counts[word]
        if not pairs:
            break
        best = min(pairs, key=lambda pair: (-pairs[pair], pair))  # ties go to the smaller pair, so training is repeatable
        if pairs[best] < 2:
            break
        merges.append(best)
        words = {word: _merge(symbols, best) for word, symbols in words.items()}
    return merges


def bpe_tokenizer(merges: Sequence[tuple[str, str]]) -> Tokenizer:
    """Split text into characters, then apply the learned merges, earliest-learned first."""
    rank = {pair: i for i, pair in enumerate(merges)}

    def tokenize(text: str) -> list[str]:
        out: list[str] = []
        for word in text.split():
            symbols = list(WORD_START + word)
            while found := [(rank[p], p) for p in zip(symbols, symbols[1:]) if p in rank]:
                symbols = _merge(symbols, min(found)[1])
            out += symbols
        return out

    return tokenize


@dataclass(frozen=True)
class Row:
    name: str
    tokens: list[str]
    chars: int

    @property
    def count(self) -> int:
        return len(self.tokens)

    @property
    def chars_per_token(self) -> float:
        return self.chars / self.count if self.tokens else 0.0


def compare(text: str, tokenizers: Mapping[str, Tokenizer]) -> list[Row]:
    require(text)
    if not tokenizers:
        raise HFError("there are no tokenizers to compare")
    return [Row(name, list(tokenize(text)), len(text)) for name, tokenize in tokenizers.items()]


def table(rows: Sequence[Row], show_tokens: bool = False) -> str:
    width = max([len(r.name) for r in rows] + [len("tokenizer")])
    lines = [f"{'tokenizer':<{width}}  {'tokens':>6}  {'chars/token':>11}"]
    for row in rows:
        lines.append(f"{row.name:<{width}}  {row.count:>6}  {row.chars_per_token:>11.2f}")
        if show_tokens:
            lines.append("    " + " | ".join(row.tokens))
    return "\n".join(lines)


def load_tokenizer(name: str) -> Any:
    """A real tokenizer from the Hub or a local folder. Needs ``transformers``, not ``torch``."""
    try:
        from transformers import AutoTokenizer
    except ImportError as err:
        raise HFError(INSTALL) from err
    try:
        return AutoTokenizer.from_pretrained(name)
    except (OSError, ValueError) as err:
        raise HFError(f"could not load the tokenizer {name}: {err}") from err


def hf_specials(tokenizer: Any) -> list[str]:
    """Every special token the tokenizer knows, including the added ones such as ``<|eot_id|>``."""
    added = (t.content for t in tokenizer.added_tokens_decoder.values() if t.special)
    return sorted({*tokenizer.all_special_tokens, *added})


def hf_render(tokenizer: Any, messages: Sequence[Mapping[str, Any]], add_generation_prompt: bool = True) -> str:
    """The prompt the model's own chat template builds, as text."""
    if not getattr(tokenizer, "chat_template", None):
        raise HFError("this tokenizer has no chat template")
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    except Exception as err:  # the Jinja template raises its own error types
        raise HFError(f"the chat template rejected the messages: {err}") from err
