# Day 21: Batch JSONL builder and result parser

**Course link:** Week 6, Day 2 (batch processing).

## What I built

`src/genai30/batch/` (standard library only; it reuses Day 20's `read_jsonl` and `write_jsonl`).

- **`build_requests`:** one `/v1/chat/completions` request line per prompt, each with a `custom_id`.
- **`write_batches`:** checks everything first (unique ids, one endpoint, one model), then writes `part-001.jsonl` and so on, each under 50,000 requests and 200 MB.
- **`match`:** joins output and error files to the requests by `custom_id` and reports answered, failed, truncated, missing and unknown.
- **`retry_requests`:** only what could work next time: missing, expired, 408, 429 and 5xx.

## Try it

```bash
pytest tests/test_day21_batch_jsonl.py      # 58 tests, all offline
python days/day21_batch_jsonl/demo.py       # offline, after pip install -e .
python -m genai30.batch build prompts.jsonl --out parts/ --model YOUR_MODEL --option max_completion_tokens=200
# upload each part, run the batch, download its output and error files, then:
python -m genai30.batch parse --requests parts/*.jsonl --results output.jsonl errors.jsonl --out answers.jsonl --retry retry/
```

`prompts.jsonl` holds one object per line, such as `{"id": "a1", "prompt": "..."}`. The id is optional.

## What I learned

- **Order means nothing.** Output lines can come back shuffled, so `custom_id` is the only link.
- **Failures arrive in a second file.** Without the error file, a rejected request looks missing and gets sent again.
- **HTTP 200 is not the same as a good answer.** It can be cut off (`finish_reason: length`) or a refusal.
- **Count bytes, not characters.** The size limit is on the file, and non-ASCII text takes more than one byte.

## Limits

- Upload, batch creation and status polling are not built, and nothing was run against a real batch API. Line shapes and limits follow the [OpenAI](https://developers.openai.com/api/docs/guides/batch) and [Groq](https://console.groq.com/docs/batch) docs as of December 2026.
- The parser reads chat completions answers. A `/v1/responses` batch would show as "no text".
- Parse only after the batch has finished, or `--retry` picks up requests that are still running.
- Everything is held in memory.
