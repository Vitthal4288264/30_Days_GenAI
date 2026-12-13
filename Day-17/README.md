# Day 17: RAG pipeline with conversation history and citations

A self-contained snapshot. It extends Day 16's `genai30.rag`, so the Day 15 and Day 16 code and tests are carried forward, with Day 1's `llm/client.py`. Nothing here needs `pip install`.

## What was built

- `src/genai30/rag/chat.py` (new): `RagChat`, `Answer`, `check_citations`, `format_sources`, `format_answer`
- `src/genai30/rag/__init__.py`: exports the new names
- `tests/test_day17_rag_pipeline.py`: 59 tests

`RagChat.ask` searches the store, drops weak hits, sends the rest as numbered sources with the earlier turns, and checks the `[S1]` markers in the reply. With no relevant source it does not call the model.

## How to run

```bash
# from the repository root
pytest Day-17                 # Day 15, 16 and 17 tests, all offline (three need pypdf and skip without it)

python Day-17/demo.py                                  # a short conversation and two refusals, offline
python Day-17/demo.py "how do I install the tool"      # your own questions, asked in order
python Day-17/demo.py --provider ollama "how do refunds work?"   # a real model; needs a running server
```

Offline, the replies come from a stand-in that repeats the top source; it is not a model.

## What I learned

- A similarity search always returns something, so "not found" needs a cutoff tuned to the embedder.
- A follow-up needs the earlier question in the search, and results of two queries should be merged by rank.
- History should drop old citation numbers, which would point at different chunks next turn.

More detail and the known limits: [days/day17_rag_pipeline/README.md](../days/day17_rag_pipeline/README.md)
