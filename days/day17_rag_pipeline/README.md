# Day 17: RAG pipeline with conversation history and citations

**Course link:** Week 5, Day 3 (the complete RAG pipeline).

## What I built

`src/genai30/rag/chat.py` (139 lines, standard library only). It joins Day 16's `VectorStore` to Day 1's `ChatClient`.

- `RagChat(store, client).ask(question)` searches, sends the hits as sources `S1`, `S2`, ... after the earlier turns, and returns an `Answer`.
- **Cutoff:** hits scoring below `min_score` are dropped. If none are left, the model is not called and the answer says nothing was found.
- **Follow-ups:** the question is searched alone and again with up to two earlier questions. The two result lists take turns, so a change of topic is not buried under the old one.
- **Citations:** `[S1]` markers in the reply are matched to chunks. Numbers that were never sent are removed and listed in `answer.unknown`. `format_answer` prints file, character range and heading.
- **Limits:** `max_turns` of history and `max_context_chars` of sources (the best chunk is always sent whole).
- History is stored without the old markers, because `[S1]` means a different chunk on the next turn.

## Try it

```bash
pytest tests/test_day17_rag_pipeline.py
python days/day17_rag_pipeline/demo.py             # offline, after pip install -e .
python days/day17_rag_pipeline/demo.py --provider ollama --docs docs/ "how do refunds work?"
```

Offline, the demo's replies come from a stand-in that repeats the top source; it is not a model. The `--provider` path needs a running server and has not been tried against a real model.

```python
from genai30.llm.client import ChatClient
from genai30.rag import RagChat, VectorStore, api_embedder, chunk_documents, format_answer, load_directory

store = VectorStore(api_embedder("ollama", model="<your embedding model>"))
store.index(chunk_documents(load_directory("docs/"), "heading", size=800))
chat = RagChat(store, ChatClient("ollama"), min_score=0.4)  # tune the cutoff for your embedder
print(format_answer(chat.ask("how do refunds work?", temperature=0)))
```

## Limits

- The right `min_score` depends on the embedder. The default 0.2 is a starting point, not a measured value; Day 18's retrieval metrics are the way to choose.
- After the first turn the cutoff cannot tell an unrelated question from a follow-up, because the earlier questions still match. Then only the system prompt asks the model to say it does not know. Rewriting the query (Day 19) is the proper fix.
- A valid citation shows which chunk the model pointed at, not that the chunk supports the sentence.
- Ranges such as `[S1-S3]` are not read as citations.
- Text in a document can still try to steer the model. It is kept out of the system prompt and cannot close its own source block, but that does not make it safe.

## What I learned

- A similarity search always returns something. Saying "not found" needs a cutoff, and the cutoff needs an embedder that separates related from unrelated text. With plain word hashing, "what is the weather in Oslo" scored the same as a real refund question, so the demo drops common words before hashing.
- Scores from two different queries are not comparable, so merge by rank, not by score.
- A follow-up such as "is that faster at weekends" shares no words with the answer; the earlier question has to join the search.
- `[S1]` is safer to parse than `[1]`: code like `items[0]` and footnotes in documents are not mistaken for citations.
