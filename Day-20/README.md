# Day 20: Dataset curation (dedupe, length filter, weighted sampling, splits, JSONL export)

A self-contained snapshot. This is a new feature that does not extend Day 19's `rag` code, and it makes no model call, so nothing is carried forward. Nothing here needs `pip install`.

## What was built

- `src/genai30/curation/steps.py` (119 lines): length filter, dedupe, balance weights, weighted sampling, stratified splits
- `src/genai30/curation/pipeline.py` (90 lines): `curate`, the `Report`, JSONL reading and writing
- `src/genai30/curation/__main__.py` (45 lines): `python -m genai30.curation`
- `tests/test_day20_dataset_curation.py`: 54 tests

## How to run

```bash
# from the repository root
pytest Day-20             # 54 tests, all offline
python Day-20/demo.py     # offline demo on a made-up, lopsided catalogue
cd Day-20/src && python -m genai30.curation ../../raw.jsonl --out ../../sets --by category --sample 1000
```

## What I learned

- Balancing cannot invent data: a rare group can only be sampled as far as it has records.
- Dedupe before splitting, or a copy in train can have its twin in test.
- Rounding each small group on its own gives train everything; dealing records across groups does not.
- Read JSONL line by line, not with `str.splitlines()`, which also breaks on U+2028.

More detail: [days/day20_dataset_curation/README.md](../days/day20_dataset_curation/README.md)
