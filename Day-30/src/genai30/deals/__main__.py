"""Command line: ``python -m genai30.deals feed.json --provider ollama --limit 3``."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from ..llm.client import PROVIDERS, ChatClient, LLMError, Transport
from .scanner import load_feed, scan_deals
from .structured import StructuredOutputError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m genai30.deals", description="Pick the best deals from a feed.")
    parser.add_argument("feed", help='JSON list of {"title", "description", "url"} objects')
    parser.add_argument("--provider", default="ollama", choices=sorted(PROVIDERS))
    parser.add_argument("--model", help="default: $<PROVIDER>_MODEL")
    parser.add_argument("--limit", type=int, default=3, help="most deals to ask for")
    parser.add_argument("--retries", type=int, default=2, help="extra tries when a reply does not validate")
    return parser


def main(argv: Sequence[str] | None = None, *, transport: Transport | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        client = ChatClient(args.provider, model=args.model, transport=transport)
        result = scan_deals(client, load_feed(args.feed), limit=args.limit, retries=args.retries)
    except StructuredOutputError as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    except (OSError, ValueError, LLMError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    print(f"{len(result.value.deals)} deal(s), {result.retries} retr{'y' if result.retries == 1 else 'ies'}")
    for deal in result.value.deals:
        print(f"${deal.price:>10,.2f}  {deal.title}\n            {deal.summary}\n            {deal.url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
