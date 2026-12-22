"""Command line: ``python -m genai30.finetune check FILE`` and ``python -m genai30.finetune wait JOB_ID``."""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Sequence

from ..llm.client import PROVIDERS
from .jobs import Fetch, JobError, format_state, http_fetcher, wait
from .validate import MAX_TOKENS, MIN_EXAMPLES, validate_file


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m genai30.finetune", description="Fine-tuning data and jobs.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="validate a chat JSONL training file")
    check.add_argument("file")
    check.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="per example; use your provider's number")
    check.add_argument("--min-examples", type=int, default=MIN_EXAMPLES)
    check.add_argument("--epochs", type=int, help="with --price-per-mtok, print a cost estimate")
    check.add_argument("--price-per-mtok", type=float, help="USD per million trained tokens, from your provider")
    check.add_argument("--limit", type=int, default=20, help="how many issues to print")
    job = commands.add_parser("wait", help="poll a fine-tuning job until it finishes")
    job.add_argument("job_id")
    job.add_argument("--provider", default="openai", choices=sorted(PROVIDERS))
    job.add_argument("--base-url", help="default: the provider's base URL")
    job.add_argument("--interval", type=float, default=10.0, help="seconds between polls at first")
    job.add_argument("--max-interval", type=float, default=120.0)
    job.add_argument("--timeout", type=float, default=6 * 3600.0, help="seconds to wait before giving up")
    return parser


def main(argv: Sequence[str] | None = None, *, fetch: Fetch | None = None, sleep=time.sleep,
         clock=time.monotonic) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "check":
            report = validate_file(args.file, max_tokens=args.max_tokens, min_examples=args.min_examples)
            print(report.format(args.limit))
            if args.epochs is not None and args.price_per_mtok is not None:
                print(f"estimated training cost: ${report.cost(args.epochs, args.price_per_mtok):,.2f} "
                      f"for {args.epochs} epoch(s) at ${args.price_per_mtok} per million tokens")
            return 0 if report.ok else 1
        provider = PROVIDERS[args.provider]
        if fetch is None:
            key = os.environ.get(provider.api_key_env) if provider.api_key_env else None
            if provider.api_key_env and not key:
                raise JobError(f"missing API key: set {provider.api_key_env}")
            fetch = http_fetcher(args.base_url or provider.base_url, key)
        state = wait(args.job_id, fetch, interval=args.interval, max_interval=args.max_interval,
                     timeout=args.timeout, on_update=lambda s: print(format_state(s), flush=True), sleep=sleep, clock=clock)
        if state.succeeded:
            print(f"use this model: {state.fine_tuned_model}")
        return 0 if state.succeeded else 1
    except (OSError, ValueError, JobError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
