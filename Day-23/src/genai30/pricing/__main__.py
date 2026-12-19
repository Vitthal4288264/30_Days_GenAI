"""Command line: ``python -m genai30.pricing items.jsonl --forest`` compares the baselines on your own data."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from ..curation.pipeline import read_jsonl
from ..curation.steps import split
from .compare import compare, format_table
from .models import ForestBaseline, MeanBaseline, RidgeBaseline


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m genai30.pricing",
                                     description="Fit price baselines on a train split and score them on a test split.")
    parser.add_argument("input", help="JSONL file, one object per line with a text and a price")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--price-field", default="price")
    parser.add_argument("--test-share", type=float, default=0.2, help="share of records held out for scoring")
    parser.add_argument("--alpha", type=float, default=1.0, help="ridge penalty")
    parser.add_argument("--max-features", type=int, default=1000, help="most words to keep as columns")
    parser.add_argument("--log", action="store_true", help="fit log(1 + price) instead of the price")
    parser.add_argument("--forest", action="store_true", help="also fit a random forest (needs scikit-learn)")
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if not 0 < args.test_share < 1:
            raise ValueError("--test-share must be between 0 and 1")
        parts = split(read_jsonl(args.input), {"train": 1 - args.test_share, "test": args.test_share}, args.seed)
        models = {"mean": MeanBaseline("mean"), "median": MeanBaseline("median"),
                  "ridge": RidgeBaseline(args.alpha, args.max_features, log_target=args.log)}
        if args.forest:
            models["forest"] = ForestBaseline(args.trees, args.max_features, log_target=args.log, seed=args.seed)
        rows = compare(models, parts["train"], parts["test"], text_field=args.text_field, price_field=args.price_field)
        print(f"train {len(parts['train'])} records, test {len(parts['test'])} records")
        print(format_table(rows))
    except (OSError, ValueError, ImportError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
