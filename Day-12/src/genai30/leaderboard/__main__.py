"""Command line: ``python -m genai30.leaderboard battles.jsonl``; add ``--prompts`` to run new battles first."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Sequence

from genai30.llm.arena import clients_from_specs
from genai30.llm.client import LLMError

from .elo import append_battles, bootstrap, format_leaderboard, leaderboard, load_battles
from .judge import run_battles


def main(argv: Sequence[str] | None = None, build: Callable = clients_from_specs) -> int:
    parser = argparse.ArgumentParser(prog="python -m genai30.leaderboard", description="Rank models with Elo.")
    parser.add_argument("battles", help="JSONL file with model_a, model_b and winner on each line")
    parser.add_argument("--k", type=float, default=32.0, help="how far one battle moves a rating")
    parser.add_argument("--rounds", type=int, default=200, help="bootstrap samples for the range (0 turns it off)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompts", help="run new battles first: a text file with one prompt per line")
    parser.add_argument("--models", nargs="+", help="contestants as provider or provider:model")
    parser.add_argument("--judge", help="judge model as provider or provider:model")
    args = parser.parse_args(argv)
    if any((args.prompts, args.models, args.judge)) and not all((args.prompts, args.models, args.judge)):
        parser.error("--prompts, --models and --judge go together")
    try:
        if args.prompts:
            prompts = [line.strip() for line in Path(args.prompts).read_text("utf-8-sig").splitlines() if line.strip()]
            append_battles(args.battles, [])  # an unwritable path fails here, before paying for model calls
            load_battles(args.battles)  # and so does a bad file
            judge = build([args.judge])[args.judge]
            new, skipped = run_battles(prompts, build(args.models), judge, temperature=0)
            append_battles(args.battles, new)
            print(f"added {len(new)} battles to {args.battles}", file=sys.stderr)
            for note in skipped:
                print(f"skipped: {note}", file=sys.stderr)
        battles = load_battles(args.battles)
        if not battles:
            raise ValueError(f"no battles in {args.battles}")
        ranges = bootstrap(battles, args.rounds, args.seed, args.k) if args.rounds else None
        print(format_leaderboard(leaderboard(battles, args.k), ranges))
    except (LLMError, OSError, ValueError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
