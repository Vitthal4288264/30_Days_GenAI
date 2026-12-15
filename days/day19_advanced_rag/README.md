# Day 19: Advanced RAG with query rewriting, expansion, rank fusion and re-ranking

**Course link:** Week 5, Day 5 (advanced RAG techniques).

## What I built

`src/genai30/rag/advanced.py` (standard library only). Four steps that each work alone, plus a retriever that chains them.

- **`rewrite_query`:** turns a follow-up such as "how long does it take?" into a question that stands alone, using the last few turns. With no history the model is not called.
- **`expand_query`:** the question plus up to `n` rephrasings from the model, to bridge the gap between how people ask and how the documents are worded. Accepts a JSON list or plain lines.
- **`reciprocal_rank_fusion`:** merges several ranked lists. A chunk scores the sum of `weight / (k + rank)` over the lists that hold it. Only positions count, so lists from different queries can be mixed, and a chunk several phrasings find rises.
- **`rerank`:** scores each candidate against the question with a pluggable scorer and sorts. `overlap_scorer` is offline (share of the question's content words found); `llm_scorer` asks a model for a grade from 0 to 10. Unlike vector scores, a re-ranker's scores mean the same for every question, so `min_score` can be used here.
- **`AdvancedRetriever`:** rewrite, expand, search each phrasing, drop hits with no vector score, fuse, re-rank the top `pool`, return `k`. Calling it with a question gives hits, the shape Day 18's `evaluate` takes, so each step can be measured.

## Try it

```bash
pytest tests/test_day19_advanced_rag.py        # 63 tests, all offline
python days/day19_advanced_rag/demo.py         # offline, after pip install -e .
python days/day19_advanced_rag/demo.py --k 1
python days/day19_advanced_rag/demo.py --docs docs/ --golden golden.jsonl --provider ollama
```

```python
from genai30.rag import AdvancedRetriever, evaluate, llm_scorer

retriever = AdvancedRetriever(store, client, llm_scorer(client), k=4, expansions=3, pool=8)
hits = retriever("how long does it take?", history=[("what is a refund", "Money returned to your card.")])
print(retriever.queries)                       # what was actually searched
report = evaluate(retriever, chunks, cases, k=4)
```

The `--provider` path needs a running server plus `<PROVIDER>_MODEL` and `<PROVIDER>_EMBED_MODEL`. It has not been tried against a real model.

## What the demo shows

The same seven chunks and ten questions as Day 18 (seven answerable, three not), k=3. The "model" is a scripted stand-in with a small thesaurus I wrote for four of the questions, and the embedder only matches shared words. This is a demonstration of the steps, not a benchmark.

| Setup | recall@3 | MRR@3 | nDCG@3 | False alarms |
|---|---:|---:|---:|---:|
| vector search only | 0.86 | 0.86 | 0.86 | 1 of 3 |
| + expansion and fusion | 1.00 | 1.00 | 1.00 | 1 of 3 |
| + re-rank only | 0.86 | 0.86 | 0.86 | 1 of 3 |
| + expansion, fusion, re-rank | 1.00 | 1.00 | 1.00 | 1 of 3 |
| same, `min_score` 0.2 | 0.86 | 0.86 | 0.86 | 0 of 3 |

## What I learned

- **Fusion needs the zero-score hits gone.** A search always returns its top hits, even when nothing matches. In a list where every score is 0, the file names decide who is first, and rank fusion happily rewards that. Dropping hits at or below a `floor` (default 0) before fusing fixed it; I found this while working out a test by hand.
- **The expansion found what the question could not.** "can I get my money back" shares no content word with the refund text, so vector search returned nothing. The rephrasing "can I get my refund" found it (recall 0.86 to 1.00).
- **A word-overlap re-ranker cannot see a synonym.** It scores against the original question, gave the refund chunk 0.0, and so `min_score` 0.2 threw away the one answer only the expansion had found (recall back to 0.86). The same cutoff removed the hash-collision false alarm from Day 18 ("how do I cook rice" against the invoices chunk, 1 of 3 to 0 of 3). A cutoff on re-ranker scores is only safe with a scorer that understands meaning, such as `llm_scorer`.
- **On this sample re-ranking changes no order.** The top-3 lists are the same with and without it for all ten questions, because every question has one obvious chunk and the vector search returns only one or two hits. Re-ranking earns its cost with a wide pool and a close contest; the tests cover the reordering with hand-made scores.
- A Day 15 test that requires ASCII-only package files caught a bullet character in my source. Spelling it as `chr(0x2022)` keeps the file plain ASCII.

## Limits

- The re-ranker scores against the rewritten question only, not the expansions.
- With history, the rewritten question replaces the follow-up: the original wording is not searched, so a bad rewrite loses it.
- `llm_scorer` makes one model call per candidate (`pool` of them per question). It has only been run against a fake model.
- Fused scores mean nothing but their order, so Day 17's `RagChat` cutoff (`min_score`) does not apply to them. `AdvancedRetriever` is not wired into `RagChat` yet.
- Errors from the model are raised, not hidden: a failed expansion fails the question.
