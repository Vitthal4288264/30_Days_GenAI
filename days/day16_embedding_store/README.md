# Day 16: Embedding store (pluggable embedder, cosine search, saved to disk)

**Course link:** Week 5, Days 1 and 2 (embeddings and vector stores).

## What I built

`src/genai30/rag/store.py` (177 lines, standard library only). It takes the chunks from Day 15, turns them into vectors and searches them.

- `Embedder(name, embed)`: a name plus any function `texts -> vectors`.
- `hash_embedder()`: offline stand-in that counts words into hashed buckets.
- `api_embedder(provider, model)`: real embeddings from an OpenAI-compatible `/embeddings` endpoint, in batches. It reuses the Day 1 providers; the model comes from `model=` or `<PROVIDER>_EMBED_MODEL`.
- `VectorStore`: `index`, `search` (cosine similarity), `remove`, `save` and `load` (one JSON file).

The optional Chroma backend in the plan is not built.

## Try it

```bash
pytest tests/test_day16_embedding_store.py
python days/day16_embedding_store/demo.py          # offline, after pip install -e .
```

With a local Ollama server and an embedding model pulled:

```python
from genai30.rag import VectorStore, api_embedder, chunk_documents, load_directory

store = VectorStore(api_embedder("ollama", model="<your embedding model>"))
store.index(chunk_documents(load_directory("docs/"), "heading", size=800))
for hit in store.search("how do refunds work?"):
    print(round(hit.score, 3), hit.chunk.id, hit.chunk.heading)
store.save("store.json")
```

This path is tested with fake transports only; I have not run it against a real model.

## What I learned

- Normalise once when storing; after that cosine similarity is a dot product.
- Python's `hash()` changes between runs, so a saved store built with it would silently stop matching. SHA-256 does not.
- Save the embedder's name with the vectors. Vectors from two models cannot be compared, even when the lengths match.
- `zip` stops at the shorter list, so a length mismatch gives a wrong score, not an error, unless you check.
- Replacing a whole source on re-index avoids stale chunks when a document gets shorter.
- Word matching is not meaning: in the demo, "can I get my money back" misses the Refunds chunk.
- `search` always returns up to `k` hits, even weak ones. Day 17 has to decide what is relevant enough to cite.
