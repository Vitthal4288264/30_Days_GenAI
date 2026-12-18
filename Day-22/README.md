# Day 22: Price-prediction baselines

A self-contained snapshot. This is a new feature that does not extend Day 21's batch code; it only uses Day 20's `split` and `read_jsonl`, so the `curation` package they live in is included. Nothing here needs `pip install`, except the optional random forest, which needs scikit-learn.

## What was built

- `src/genai30/pricing/metrics.py`: MAE, RMSE, R² and a dollars-or-percent hit rate
- `src/genai30/pricing/features.py`: bag-of-words features learned from the training texts only
- `src/genai30/pricing/models.py`: mean/median baseline, ridge regression in pure Python, random forest (scikit-learn)
- `src/genai30/pricing/compare.py`: fit every model on one train set, score all on one test set
- `src/genai30/pricing/sample.py`: made-up products with a known pricing rule
- `src/genai30/pricing/__main__.py`: `python -m genai30.pricing items.jsonl`
- `tests/test_day22_price_baselines.py`: 65 tests

## How to run

```bash
# from the repository root
pytest Day-22             # 65 tests, all offline (5 skip without numpy and scikit-learn)
python Day-22/demo.py     # offline demo on made-up products
```

## What I learned

- A model has to beat the mean price before it has learned anything.
- Words that appear only in the test set must not shape the vocabulary.
- When prices multiply, fitting `log(1 + price)` helps a linear model a lot; a forest copes without it.

More detail: [days/day22_price_baselines/README.md](../days/day22_price_baselines/README.md)
