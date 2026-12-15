# Day 19: Advanced RAG with query rewriting, expansion, rank fusion and re-ranking

A self-contained snapshot. It builds on the retrieval from Days 15 to 18, so the `genai30.rag` code and the Day 15 to 18 tests are carried forward. Nothing here needs `pip install`.

## What was built

- `src/genai30/rag/advanced.py` (new): `rewrite_query`, `expand_query`, `reciprocal_rank_fusion`, `rerank`, `overlap_scorer`, `llm_scorer` and `AdvancedRetriever`
- `src/genai30/rag/__init__.py`: exports the new names
- `tests/test_day19_advanced_rag.py`: 63 tests

The retriever rewrites a follow-up, searches with several phrasings, fuses the rankings by position and re-ranks the best candidates. Called with a question it returns hits, so Day 18's `evaluate` can measure each step.

## How to run

```bash
# from the repository root
pytest Day-19                     # Day 15 to 19 tests, all offline

python Day-19/demo.py             # scripted model and a word-matching embedder, five setups compared
python Day-19/demo.py --k 1
python Day-19/demo.py --docs docs/ --golden golden.jsonl --provider ollama   # your data, a running server
```

## What I learned

- Rank fusion rewards a zero-score hit that happens to be first, so hits with no vector score are dropped before fusing.
- Expansion lifted recall@3 from 0.86 to 1.00 on the small sample, with a scripted model, so read it as a demonstration only.
- A word-overlap re-ranker cannot see a synonym, so a cutoff on its scores removes right answers as well as false alarms.

More detail, the measured numbers and the limits: [days/day19_advanced_rag/README.md](../days/day19_advanced_rag/README.md)
