# Day 21: Batch JSONL builder and result parser

A self-contained snapshot. This is a new feature that does not extend Day 20's pipeline; it only uses its `read_jsonl` and `write_jsonl`, so the `curation` package those live in is included. No model call, and nothing here needs `pip install`.

## What was built

- `src/genai30/batch/build.py`: request lines, checks, and splitting by count and size
- `src/genai30/batch/results.py`: parse output and error files, match by `custom_id`, pick retries
- `src/genai30/batch/__main__.py`: `python -m genai30.batch build | parse`
- `tests/test_day21_batch_jsonl.py`: 58 tests

## How to run

```bash
# from the repository root
pytest Day-21             # 58 tests, all offline
python Day-21/demo.py     # offline demo with made-up provider answers
```

## What I learned

- `custom_id` is the only link between a request and its answer.
- Failed and expired requests arrive in a separate error file.
- An HTTP 200 answer can still be cut off or a refusal.

More detail: [days/day21_batch_jsonl/README.md](../days/day21_batch_jsonl/README.md)
