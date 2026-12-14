# Day 18: RAG evals with recall@k, MRR and nDCG

**Course link:** Week 5, Day 4 (retrieval metrics).

## What I built

`src/genai30/rag/evals.py` (standard library only). It scores any retriever, a function from a question to a list of `Hit`s, against a golden set.

- **Golden set:** each question lists the passages that answer it, quoted from the documents. A chunk is relevant when it has the same source and contains the passage (case and line breaks are ignored). No chunk ids, so the set survives a change of chunk size or strategy.
- **recall@k:** share of the passages found in the top k.
- **MRR@k:** 1 / rank of the first relevant chunk, averaged over the questions.
- **nDCG@k:** rewards relevant chunks near the top, compared with the best order of all indexed chunks. An optional `grade` marks the passages that matter more.
- **Unanswerable questions** (`"relevant": []`): counted as a false alarm when the retriever still returns something.
- `sweep_cutoffs` reports all of this for several `min_score` values, searching each question only once.
- A passage that no chunk contains (cut in two by the chunker, or misquoted) counts as a miss and is listed. A source name that matches no chunk is an error.

## Try it

```bash
pytest tests/test_day18_rag_evals.py
python days/day18_rag_evals/demo.py            # offline, after pip install -e .
python days/day18_rag_evals/demo.py --k 1
python days/day18_rag_evals/demo.py --docs docs/ --golden golden.jsonl --provider ollama
```

The `--provider` path needs a running server and `<PROVIDER>_EMBED_MODEL`; it has not been tried against a real model.

A golden set is one JSON object per line:

```json
{"question": "how long does a refund take", "relevant": [{"source": "billing.md", "text": "five working days"}]}
{"question": "what is the weather in Oslo", "relevant": []}
```

```python
from genai30.rag import evaluate, format_report, load_golden

report = evaluate(lambda q: store.search(q, 4), chunks, load_golden("golden.jsonl"), k=4)
print(format_report(report))
```

`chunks` is the list that was indexed. Ask the retriever for at least `k` hits.

## What the demo shows

Seven small chunks, seven answerable and three unanswerable questions, k=3. This is far too small to be a benchmark.

| Embedder | Cutoff | recall@3 | False alarms |
|---|---:|---:|---:|
| word hashing | 0.10 | 0.86 | 3 of 3 |
| word hashing | 0.20 (Day 17's default) | 0.43 | 1 of 3 |
| word hashing without common words | 0.10 | 0.86 | 1 of 3 |
| word hashing without common words | 0.20 | 0.57 | 1 of 3 |

## What I learned

- With plain word hashing, Day 17's default `min_score=0.2` throws away more than half of the right answers here. A cutoff has to be measured for each embedder.
- A store returns k hits even when all of them score 0. For "can I get my money back", which shares no content word with the refund text, the right chunk still reached the top 3 because ties are ordered by file name. The demo now drops zero scores before scoring.
- "how do I cook rice" still matched a chunk about invoices: "cook" and "month" fall in the same one of 256 hash buckets. The false-alarm list showed it.
- Recall alone does not show order. MRR and nDCG drop when the right chunk is third instead of first.

## Limits

- Matching a quoted passage is strict: a chunk that answers in other words is not counted.
- With overlapping chunks, each copy of a passage is relevant for nDCG, so compare nDCG between runs with the same chunking. recall@k counts each passage once.
- A chunk holding two passages earns the higher grade once in nDCG.
- These are retrieval metrics only. They say nothing about the quality of the final answer; an LLM judge is not built.
