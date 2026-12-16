"""Command line: ``python -m genai30.curation raw.jsonl --out sets/ --by category --sample 1000``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .pipeline import curate, read_jsonl, write_jsonl
from .steps import SPLITS


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m genai30.curation", description="Clean, sample and split JSONL.")
    parser.add_argument("input", help="JSONL file, one object per line")
    parser.add_argument("--out", help="folder for train.jsonl, val.jsonl and test.jsonl (without it, only a report)")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--min-chars", type=int, default=1)
    parser.add_argument("--max-chars", type=int)
    parser.add_argument("--sample", type=int, help="keep at most this many records")
    parser.add_argument("--by", help="field to balance the sample over and to stratify the splits on")
    parser.add_argument("--power", type=float, default=1.0, help="0 samples evenly, 1 weighs every group the same")
    parser.add_argument("--split", type=float, nargs=3, default=list(SPLITS.values()), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        parts, report = curate(read_jsonl(args.input), text_field=args.text_field, min_chars=args.min_chars,
                               max_chars=args.max_chars, sample=args.sample, by=args.by, power=args.power,
                               fractions=dict(zip(SPLITS, args.split)), seed=args.seed)
        if args.out:
            targets = {name: Path(args.out) / f"{name}.jsonl" for name in parts}
            if any(target.resolve() == Path(args.input).resolve() for target in targets.values()):
                raise ValueError("--out would overwrite the input file")
            for name, target in targets.items():
                write_jsonl(target, parts[name])
        print(report.format())
    except (OSError, ValueError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
