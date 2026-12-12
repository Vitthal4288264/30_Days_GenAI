# Day 16: Embedding store (pluggable embedder, cosine search, saved to disk)

A self-contained snapshot. It extends Day 15's `genai30.rag`, so Day 15's code and tests are carried forward. Day 1's `llm/client.py` comes too, because the API embedder uses its providers. Nothing here needs `pip install`.

## What was built

- `src/genai30/rag/store.py` (new): `Embedder`, `hash_embedder` (offline), `api_embedder` (OpenAI-compatible `/embeddings`), and `VectorStore` with `index`, `search`, `remove`, `save`, `load`
- `src/genai30/rag/__init__.py`: exports the new names
- `tests/test_day16_embedding_store.py`: 61 tests

The optional Chroma backend in the plan is not built.

## How to run

```bash
# from the repository root
pytest Day-16            # Day 15 and Day 16 tests, all offline (three need pypdf and skip without it)

python Day-16/demo.py                              # index, save, load and search two small documents
python Day-16/demo.py "how do I upgrade the tool"  # your own question
```

## What I learned

- Save the embedder's name with the vectors: two models' vectors cannot be compared.
- Do not use Python's `hash()` for anything saved to disk; it changes between runs.
- Check vector lengths yourself, because `zip` silently drops the extra numbers.

More detail: [days/day16_embedding_store/README.md](../days/day16_embedding_store/README.md)
