# Day 18: RAG evals with recall@k, MRR and nDCG

A self-contained snapshot. It measures the retrieval built so far, so Day 17's `genai30.rag` code and the Day 15 to 17 tests are carried forward. Nothing here needs `pip install`.

## What was built

- `src/genai30/rag/evals.py` (new): `evaluate`, `sweep_cutoffs`, `load_golden`, `recall_at_k`, `reciprocal_rank`, `ndcg_at_k` and text reports
- `src/genai30/rag/__init__.py`: exports the new names
- `tests/test_day18_rag_evals.py`: 50 tests

A golden set lists, for each question, the passages that answer it, quoted from the documents, so it still works after the chunking changes. Questions with no passage measure false alarms.

## How to run

```bash
# from the repository root
pytest Day-18                     # Day 15 to 18 tests, all offline (three need pypdf and skip without it)

python Day-18/demo.py             # two offline embedders, per-question report and a cutoff sweep
python Day-18/demo.py --k 1
python Day-18/demo.py --docs docs/ --golden golden.jsonl --provider ollama   # your data, a running server
```

## What I learned

- Day 17's default cutoff of 0.2 loses more than half of the right answers with word hashing; a cutoff must be measured.
- Zero-score ties can look like a find, so the retriever should drop them.
- A false alarm turned out to be a hash collision.

More detail, the measured numbers and the limits: [days/day18_rag_evals/README.md](../days/day18_rag_evals/README.md)
