"""Command line: ``python -m genai30.batch build ...`` and ``python -m genai30.batch parse ...``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from ..curation.pipeline import read_jsonl, write_jsonl
from .build import MAX_BYTES, MAX_REQUESTS, build_requests, write_batches
from .results import match, retry_requests


def _option(text: str) -> tuple[str, object]:
    key, separator, value = text.partition("=")
    if not separator or not key:
        raise argparse.ArgumentTypeError("use key=value")
    try:
        return key, json.loads(value)
    except ValueError:
        return key, value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m genai30.batch", description="Batch API JSONL files.")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="prompts to request files")
    build.add_argument("input", help="JSONL file of prompts")
    build.add_argument("--out", required=True, help="folder for part-001.jsonl and so on")
    build.add_argument("--model", default=os.environ.get("BATCH_MODEL"), help="default: $BATCH_MODEL")
    build.add_argument("--system")
    build.add_argument("--text-field", default="prompt")
    build.add_argument("--id-field", default="id")
    build.add_argument("--option", type=_option, action="append", default=[], help="body setting, key=value")
    build.add_argument("--max-requests", type=int, default=MAX_REQUESTS)
    build.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    parse = commands.add_parser("parse", help="join result files to the requests")
    parse.add_argument("--requests", nargs="+", required=True, help="the part files you uploaded")
    parse.add_argument("--results", nargs="+", required=True, help="output and error files, oldest first")
    parse.add_argument("--out", help="write the answers to this JSONL file")
    parse.add_argument("--retry", help="folder for the requests worth sending again")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "build":
            requests = build_requests(read_jsonl(args.input), args.model, system=args.system,
                                      text_field=args.text_field, id_field=args.id_field,
                                      options=dict(args.option))
            paths = write_batches(args.out, requests, args.max_requests, args.max_bytes)
            print(f"{len(requests)} requests in {len(paths)} file(s): {', '.join(map(str, paths))}")
            return 0
        requests = [line for path in args.requests for line in read_jsonl(path)]
        report = match(requests, (line for path in args.results for line in read_jsonl(path)))
        print(report.format())
        if args.out:
            if Path(args.out).resolve() in {Path(p).resolve() for p in args.requests + args.results}:
                raise ValueError("--out would overwrite an input file")
            write_jsonl(args.out, [{"custom_id": r.custom_id, "text": r.text, "finish_reason": r.finish_reason}
                                   for r in report.answered])
        if args.retry:
            again = retry_requests(requests, report)
            if again:
                write_batches(args.retry, again)
            print(f"{len(again)} request(s) to retry")
    except (OSError, ValueError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
