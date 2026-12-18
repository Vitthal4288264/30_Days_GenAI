"""Offline demo: guess prices from product text with a mean, a bag-of-words ridge model and a random forest.

The products are made up (see ``genai30.pricing.sample``), so nothing is downloaded.
Run: python Day-22/demo.py
"""

import sys
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.curation import split  # noqa: E402
from genai30.pricing import (ForestBaseline, MeanBaseline, RidgeBaseline, compare, format_table,  # noqa: E402
                             synthetic_items)


def main() -> None:
    parts = split(synthetic_items(600, seed=1), {"train": 0.8, "test": 0.2}, seed=1)
    train, test = parts["train"], parts["test"]
    print(f"{len(train)} train items, {len(test)} test items; example: {train[0]['text']!r} costs ${train[0]['price']}")

    ridge_log = RidgeBaseline(log_target=True)
    models = {"mean": MeanBaseline(), "median": MeanBaseline("median"), "ridge": RidgeBaseline(), "ridge (log)": ridge_log}
    if find_spec("sklearn"):
        models["forest"] = ForestBaseline(n_trees=60)
    else:
        print("scikit-learn is not installed, so the forest is skipped (pip install -e .[ml])")
    print(format_table(compare(models, train, test)))

    up, down = ridge_log.top_words(4)
    print("words that raise the price:", ", ".join(f"{word} ({weight:+.2f})" for word, weight in up))
    print("words that lower it:       ", ", ".join(f"{word} ({weight:+.2f})" for word, weight in down))


if __name__ == "__main__":
    main()
