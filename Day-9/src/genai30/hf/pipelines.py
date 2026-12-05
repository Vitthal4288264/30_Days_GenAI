"""Day 9: Hugging Face pipelines from the command line: sentiment, named entities and question answering.

``transformers`` and ``torch`` are imported only inside the functions that need them, so importing this module,
``--help`` and the result handling work without them. Question answering lives in ``qa.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .qa import Answer, ExtractiveQA, HFError, answer_question, require, trim

TASKS = {"sentiment": "sentiment-analysis", "ner": "token-classification", "qa": "question-answering"}
INSTALL = "running a model needs Hugging Face libraries: pip install -e .[hf]"


@dataclass(frozen=True)
class Sentiment:
    text: str
    label: str
    score: float


@dataclass(frozen=True)
class Entity:
    label: str
    text: str
    score: float
    start: int | None = None
    end: int | None = None


def model_name(task: str, model: str | None = None) -> str | None:
    """The ``model`` argument, else HF_SENTIMENT_MODEL / HF_NER_MODEL / HF_QA_MODEL, else None."""
    return model or os.environ.get(f"HF_{task.upper()}_MODEL") or None


def analyze_sentiment(pipe: Callable, texts: Sequence[str]) -> list[Sentiment]:
    """One label per non-blank text. Texts longer than the model allows are truncated."""
    kept = [text for text in texts if text.strip()]
    require(*kept)
    return [Sentiment(t, r["label"], float(r["score"])) for t, r in zip(kept, pipe(kept, truncation=True), strict=True)]


def find_entities(pipe: Callable, text: str, min_score: float = 0.0) -> list[Entity]:
    """Named entities, quoted from the original text (the model's own ``word`` may lose case or spacing)."""
    require(text)
    found = []
    for item in pipe(text):
        label, score = item.get("entity_group") or item["entity"], float(item["score"])
        if score < min_score:
            continue
        if item.get("start") is None or item.get("end") is None:  # slow tokenizers give no offsets
            found.append(Entity(label, item["word"], score))
        else:
            words, start, end = trim(text, int(item["start"]), int(item["end"]))
            found.append(Entity(label, words, score, start, end))
    return found


def load(task: str, model: str | None = None) -> Callable:
    """Load the runner for ``task``. Without a model name, sentiment and NER use the transformers default."""
    if task not in TASKS:
        raise HFError(f"unknown task {task!r}; choose from {', '.join(TASKS)}")
    name = model_name(task, model)
    if task == "qa" and not name:
        raise HFError("question answering has no default model: pass --model or set HF_QA_MODEL")
    try:
        import torch  # noqa: F401  (transformers imports without it, but cannot run a model)
        import transformers
    except ImportError as err:
        raise HFError(INSTALL) from err
    try:
        if task == "qa":
            network = transformers.AutoModelForQuestionAnswering.from_pretrained(name)
            return ExtractiveQA(transformers.AutoTokenizer.from_pretrained(name), network.eval())
        extra = {"aggregation_strategy": "first"} if task == "ner" else {}  # whole words, not word pieces
        return transformers.pipeline(TASKS[task], model=name, **extra)
    except (ImportError, OSError, ValueError) as err:
        raise HFError(f"could not load the {task} model {name or '(library default)'}: {err}") from err


def _parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--model", help="Hub id or local folder (else HF_<TASK>_MODEL, else the library default)")
    shared.add_argument("--json", action="store_true", help="print the results as JSON")
    parser = argparse.ArgumentParser(prog="python -m genai30.hf", description="Run Hugging Face models locally.")
    commands = parser.add_subparsers(dest="task", required=True)
    sentiment = commands.add_parser("sentiment", parents=[shared], help="label texts as positive or negative")
    sentiment.add_argument("text", nargs="+", help="one or more texts, or - to read one per line from stdin")
    ner = commands.add_parser("ner", parents=[shared], help="find people, places and organisations")
    ner.add_argument("text", help="the text, or - to read it from stdin")
    qa = commands.add_parser("qa", parents=[shared], help="answer a question by quoting a context")
    qa.add_argument("question")
    source = qa.add_mutually_exclusive_group(required=True)
    source.add_argument("--context", help="the text that contains the answer")
    source.add_argument("--context-file", help="a UTF-8 file that contains the answer")
    for command in (ner, qa):
        command.add_argument("--min-score", type=float, default=0.0, help="hide results scoring below this")
    return parser


def main(argv: Sequence[str] | None = None, loader: Callable = load) -> int:
    """Command line entry point. The input is read and checked before any model is loaded."""
    args = _parser().parse_args(argv)
    try:
        if args.task == "sentiment":
            texts = sys.stdin.read().splitlines() if args.text == ["-"] else args.text
            texts = [text for text in texts if text.strip()]
            require(*texts)
            results: Any = analyze_sentiment(loader(args.task, args.model), texts)
            lines = [f"{r.label:<10} {r.score:.3f}  {r.text}" for r in results]
        elif args.task == "ner":
            text = sys.stdin.read() if args.text == "-" else args.text
            require(text)
            results = find_entities(loader(args.task, args.model), text, args.min_score)
            lines = [f"{r.label:<6} {r.score:.3f}  {r.text}" for r in results] or ["no entities found"]
        else:
            context = args.context if args.context is not None else Path(args.context_file).read_text("utf-8")
            require(args.question, context)
            results = answer_question(loader(args.task, args.model), args.question, context, args.min_score)
            lines = [f"{results.text}  (score {results.score:.3f}, characters {results.start}-{results.end})"
                     if results else "no answer above the minimum score"]
    except (HFError, OSError, UnicodeError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    if args.json:
        data = [asdict(r) for r in results] if isinstance(results, list) else results and asdict(results)
        lines = [json.dumps(data, ensure_ascii=False)]
    print("\n".join(lines))
    return 0
