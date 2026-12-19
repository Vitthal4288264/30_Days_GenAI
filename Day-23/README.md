# Day 23: Fine-tuning data prep and a job poller

A self-contained snapshot. It builds on Day 22's price data: the demo turns Day 22's made-up products into a chat fine-tuning file, so Day 22's `pricing` package (and the `curation` package it needs) is carried forward. The new `finetune` package also uses Day 1 and Day 3's `llm` package, which is included. No model is called, nothing is uploaded, and nothing here needs `pip install`.

## What was built

- `src/genai30/finetune/prepare.py`: records to `{"messages": [...]}` training lines from two format strings
- `src/genai30/finetune/validate.py`: checks a chat JSONL file, collects every error and warning with line numbers, estimates tokens and cost
- `src/genai30/finetune/jobs.py`: `wait` polls a fine-tuning job with backoff and retries; `http_fetcher` is the urllib call
- `src/genai30/finetune/__main__.py`: `python -m genai30.finetune check | wait`
- `tests/test_day23_finetune_prep.py`: 85 tests

## How to run

```bash
# from the repository root
pytest Day-23             # 85 tests, all offline
python Day-23/demo.py     # offline demo: a clean file, a damaged one, and a scripted job
```

## What I learned

- Find a bad training line on your machine, before the upload.
- Only assistant tokens count towards the loss, so only they set the cost estimate.
- Poll slowly while a job is queued, start over when the status changes, retry a 429, stop at a 404.
- Pass the sleep and clock in, and the tests never wait.

More detail: [days/day23_finetune_prep/README.md](../days/day23_finetune_prep/README.md)
