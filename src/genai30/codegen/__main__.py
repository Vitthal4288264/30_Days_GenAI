"""Command line: translate a Python program with one or more models and compare them, or check a translation you have.

    python -m genai30.codegen prog.py --to cpp --model ollama:<model> --model openrouter:<model>
    python -m genai30.codegen prog.py --to rust --translation prog.rs      # no model: just build, run, compare, time
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Sequence

from genai30.llm.client import ChatClient, LLMError

from .harness import ReferenceFailed, evaluate, run_reference, translate_and_check
from .languages import TARGETS, get_language
from .report import format_table
from .sandbox import ToolMissing


def build_client(spec: str) -> ChatClient:
    """``provider`` or ``provider:model``. The model can also come from <PROVIDER>_MODEL, as on Day 1."""
    kind, _, model = spec.partition(":")
    return ChatClient(kind, model or None)


def main(argv: Sequence[str] | None = None, build: Callable[[str], ChatClient] = build_client) -> int:
    parser = argparse.ArgumentParser(prog="python -m genai30.codegen", description="Translate a Python program, then build, run and time the result.")
    parser.add_argument("program", type=Path, help="the Python program; it runs first and its output is the answer key")
    parser.add_argument("--to", choices=TARGETS, default="cpp", help="target language")
    parser.add_argument("--model", action="append", default=[], metavar="SPEC", help="provider[:model]; repeat it to compare models")
    parser.add_argument("--translation", type=Path, help="check this file instead of asking a model")
    parser.add_argument("--stdin", type=Path, help="a file to feed to every run as standard input")
    parser.add_argument("--repairs", type=int, default=1, help="how often a failed translation goes back to the model")
    parser.add_argument("--repeats", type=int, default=3, help="runs per program; the fastest is reported")
    parser.add_argument("--timeout", type=float, default=20.0, help="seconds a run may take")
    parser.add_argument("--rel-tol", type=float, default=0.0, help="let numbers in the output differ by this much")
    parser.add_argument("--temperature", type=float, help="sent to models only when given")
    parser.add_argument("--show-code", action="store_true", help="print each model's last translation")
    args = parser.parse_args(argv)
    if bool(args.model) == bool(args.translation):
        parser.error("give --translation FILE, or one or more --model SPEC (not both)")
    if min(args.repeats, args.timeout) <= 0 or args.repairs < 0:
        parser.error("--repeats and --timeout must be positive, and --repairs 0 or more")
    if len(set(args.model)) != len(args.model):
        parser.error("list each model once")

    language = get_language(args.to)
    options = {} if args.temperature is None else {"temperature": args.temperature}
    try:
        clients = {spec: build(spec) for spec in args.model}  # a bad spec or a missing key fails before anything runs
        source = args.program.read_text(encoding="utf-8")
        stdin = args.stdin.read_text(encoding="utf-8") if args.stdin else ""
        reference = run_reference(source, stdin, repeats=args.repeats, timeout=args.timeout)
        check = dict(stdin=stdin, repeats=args.repeats, timeout=args.timeout, rel_tol=args.rel_tol)
        if args.translation:
            report = evaluate(args.translation.read_text(encoding="utf-8"), language, reference, **check)
            print(report.summary())
            return 0 if report.status == "ok" else 1
        rows: dict[str, list | str] = {}
        for spec, client in clients.items():
            try:
                rows[spec] = translate_and_check(client, source, language, reference=reference, repairs=args.repairs, **check, **options)
            except LLMError as err:  # one model failing to answer must not lose the others' results
                rows[spec] = str(err)
                print(f"{spec}: {err}", file=sys.stderr)
                continue
            print(f"{spec}: {rows[spec][-1].report.summary()}", file=sys.stderr)
        print(format_table(rows))
        if args.show_code:
            for spec, attempts in rows.items():
                if not isinstance(attempts, str) and attempts[-1].translation.code:
                    print(f"\n--- {spec}: last translation ---\n{attempts[-1].translation.code}", end="")
    except (LLMError, ReferenceFailed, ToolMissing, OSError, ValueError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
