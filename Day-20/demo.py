"""Offline demo: curate a made-up, lopsided product catalogue. Run: python Day-20/demo.py"""

import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.curation import curate, read_jsonl, write_jsonl  # noqa: E402

SIZES = {"electronics": 600, "kitchen": 250, "garden": 60, "books": 15}
WORDS = ["compact", "steel", "wireless", "folding", "quiet", "solar", "ceramic", "pocket", "heavy", "travel"]


def catalogue(seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    records = [{"text": f"{' '.join(rng.sample(WORDS, 3))} {category} item {i}", "category": category,
                "price": round(rng.uniform(5, 500), 2)}
               for category, size in SIZES.items() for i in range(size)]
    copies = [dict(r, text=f"  {r['text'].upper()} ") for r in rng.sample(records, 40)]
    junk = [{"text": "ok", "category": "kitchen"}, {"text": "buy now " * 100, "category": "electronics"},
            {"category": "books"}]
    mixed = records + copies + junk
    rng.shuffle(mixed)
    return mixed


def main() -> None:
    records = catalogue()
    for power in (0.0, 0.5, 1.0):
        parts, report = curate(records, min_chars=10, max_chars=300, sample=200, by="category", power=power)
        print(f"--- sample 200, balance power {power} ---")
        print(report.format())
    with tempfile.TemporaryDirectory() as folder:
        for name, part in parts.items():
            write_jsonl(Path(folder) / f"{name}.jsonl", part)
        print(f"--- first line of test.jsonl ---\n{read_jsonl(Path(folder) / 'test.jsonl')[0]}")


if __name__ == "__main__":
    main()
