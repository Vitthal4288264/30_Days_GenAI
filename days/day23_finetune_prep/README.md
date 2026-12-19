# Day 23: Fine-tuning data prep and a job poller

**Course link:** Week 6, Day 5 (fine-tuning a frontier model).

## What I built

`src/genai30/finetune/`, standard library only. It reuses Day 3's token heuristic, Day 1's provider table and Day 20's `write_jsonl`.

- **`build_examples`:** turns records into `{"messages": [...]}` training lines from two format strings, such as `prompt="{text}"` and `answer="Price is ${price:.2f}"`, plus an optional system prompt.
- **`validate_lines` and `validate_file`:** check every line of a chat JSONL file and collect all the problems, with line numbers, instead of stopping at the first. Errors: not JSON, no `messages`, a bad role, empty content, a bad `weight`, no assistant message, an example over the token limit, too few examples. Warnings: a system message that is not first, two turns in a row from one role, an example that ends on a user message, unknown keys, every assistant message at weight 0, duplicates.
- **`Report`:** estimated tokens, the part that is trained on (assistant messages without `weight: 0`), and `cost(epochs, price_per_mtok)` for a quick estimate. The price is yours to pass in.
- **`wait`:** polls a job until it succeeds, fails or is cancelled. The pause starts at `interval`, grows by `backoff`, is capped, and starts over when the status changes. Rate limits, 5xx and network errors are retried up to `max_errors` times; a bad id or key stops at once. The fetch function, the sleep and the clock are passed in.
- **`http_fetcher`:** the real fetch, a `GET <base_url>/fine_tuning/jobs/<id>` with urllib.

## Try it

```bash
pytest tests/test_day23_finetune_prep.py      # 85 tests, all offline
python days/day23_finetune_prep/demo.py       # offline, after pip install -e .
python -m genai30.finetune check train.jsonl --min-examples 10 --epochs 3 --price-per-mtok YOUR_PRICE
python -m genai30.finetune wait ftjob-abc123 --provider openai    # reads OPENAI_API_KEY
```

`check` exits 1 when there is any error, so it can gate an upload step. `wait` exits 0 only when the job succeeded, and then prints the fine-tuned model name.

## What I learned

- **A bad line is cheapest to find on your machine.** Checking takes milliseconds. Finding the same line after the upload costs a wait and sometimes a rejected job.
- **Report everything in one pass.** Fixing a file one error per run is slow, so the validator keeps going and numbers every issue.
- **Only some tokens are trained on.** The cost depends on assistant tokens times epochs. The user and system text is context. `weight: 0` moves an assistant message into the context group.
- **Back off, then start over on news.** A job sits in `queued` for a long time, so polling slows down. A status change means something happened, so the pause resets.
- **Separate "try again" from "stop".** A 429 or a dropped connection is worth another poll. A 404 or a 401 is not, and retrying it only hides the mistake.
- **A failed job is a result, not an exception.** `wait` returns it so you can read the error. Giving up (timeout or too many failed polls) raises, and the job keeps running remotely.
- **Inject time.** With the sleep and clock passed in, the 85 tests, including a six-hour timeout, run in under a tenth of a second.

## Limits

- No real fine-tuning job was created or polled. `http_fetcher` was only tested with a faked `urlopen`. The path and the status names (`validating_files`, `queued`, `running`, `succeeded`, `failed`, `cancelled`) are the OpenAI-style ones; check them against your provider. A status it does not know is treated as still running.
- Uploading the file and creating the job are not built.
- The limits `MAX_TOKENS` (16,384) and `MIN_EXAMPLES` (10) are placeholders. Providers set them per model and change them, so pass your provider's current numbers.
- Token counts use Day 3's heuristic, not a real tokenizer, and leave out the per-message overhead in the trained count. Treat the cost as a rough estimate.
- Only plain chat examples are checked. Tool calls, images and preference or reinforcement formats are not.
- Ctrl+C stops `wait`. It does not cancel the job.
- The whole file is read line by line, but the report keeps every issue in memory.
