"""Chunk a file or a folder and compare the strategies.

    python -m genai30.rag notes.md
    python -m genai30.rag docs/ --strategy heading --size 800 --min-size 200 --show 3
    python -m genai30.rag docs/ --strategy recursive --jsonl chunks.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import summarize
from .loader import LoaderError, load_directory, load_file
from .pipeline import STRATEGIES, chunk_documents, to_jsonl

HEADERS = ("Strategy", "Docs", "Chunks", "Shortest", "Mean", "Longest", "Overlap", "Mid-word edges")


def format_table(rows: list[tuple]) -> str:
    cells = [HEADERS] + [tuple(str(v) for v in row) for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(HEADERS))]
    lines = ["  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip() for row in cells]
    return "\n".join([lines[0], "  ".join("-" * w for w in widths)] + lines[1:])


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="python -m genai30.rag", description=__doc__.split("\n")[0])
    parser.add_argument("path", help="a file (.txt .md .html .pdf) or a folder of them")
    parser.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="all")
    parser.add_argument("--size", type=int, default=500, help="largest chunk: characters, or words with --unit words")
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--unit", choices=["chars", "words"], default="chars", help="fixed strategy only")
    parser.add_argument("--min-size", type=int, default=0, help="heading strategy only: join sections shorter than this")
    parser.add_argument("--show", type=int, default=0, metavar="N", help="print the first N chunks of each strategy")
    parser.add_argument("--jsonl", metavar="FILE", help="write the chunks of one strategy as JSON lines ('-' for stdout)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.jsonl and args.strategy == "all":
        print("error: --jsonl needs one --strategy (fixed, recursive or heading)", file=sys.stderr)
        return 2
    skipped: list = []
    try:
        path = Path(args.path)
        documents = load_directory(path, skipped=skipped) if path.is_dir() else [load_file(path)]
        if not documents:
            raise LoaderError(path, "no readable documents found")
        texts = {d.source: d.text for d in documents}
        rows, shown = [], []
        for name in STRATEGIES if args.strategy == "all" else [args.strategy]:
            extra = {"unit": args.unit} if name == "fixed" else {"min_size": args.min_size} if name == "heading" else {}
            chunks = chunk_documents(documents, name, size=args.size, overlap=args.overlap, **extra)
            s = summarize(chunks, texts)
            rows.append((name, len(documents), s.count, s.shortest, f"{s.mean:.0f}", s.longest, s.overlap_chars, s.mid_word_edges))
            shown.append((name, chunks))
            if args.jsonl == "-":
                sys.stdout.write(to_jsonl(chunks))
            elif args.jsonl:
                Path(args.jsonl).write_text(to_jsonl(chunks), encoding="utf-8")
    except (LoaderError, ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    for source, reason in skipped:
        print(f"skipped {source}: {reason}", file=sys.stderr)
    out = sys.stderr if args.jsonl == "-" else sys.stdout
    print(format_table(rows), file=out)
    for name, chunks in shown:
        for chunk in chunks[:args.show]:
            label = f" [{chunk.heading}]" if chunk.heading else ""
            print(f"\n-- {name} {chunk.id} chars {chunk.start}-{chunk.end}{label}\n{chunk.text}", file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
