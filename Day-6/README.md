# Day 6: Gradio streaming chat UI

A self-contained snapshot: the Day 1 client, the Day 2 summarizer, the Day 3 token estimator, the Day 4 streaming client and brochure generator and the Day 5 arena carried forward unchanged, plus the Day 6 chat UI in the new `genai30/ui` package. The terminal demo needs no `pip install`; the browser UI needs Gradio.

## What was built

- `src/genai30/ui/chat.py` (124 lines, standard library only; Gradio is imported lazily inside `build_app`)
  - `history_to_messages(history)`: Gradio history (messages dicts, old `[user, bot]` pairs, content blocks) to plain chat messages
  - `build_messages(message, history, system, max_input_tokens=None)`: system prompt first (skipped when blank), then history, then the new message; optional trimming with the Day 3 `trim_history`
  - `stream_chat(client, message, history, system, ...)`: yields the whole reply so far after each streamed piece; errors, empty messages and oversized messages become chat text
  - `make_chat_fn(client, ...)` and `build_app(client, system=..., title=...)`: the `fn(message, history, system)` function and a `gr.ChatInterface` with an editable System prompt box

## How to run

```bash
# from the repository root
pytest Day-6          # 136 tests: 109 carried forward from Days 1-5, 27 new (one skips without Gradio), all offline

# offline terminal demo: a fake model streams two replies and the cumulative yields are printed
python Day-6/demo.py

# the browser UI (pip install gradio first); offline echo model by default, or a real one
python Day-6/demo.py --ui
python Day-6/demo.py --ui ollama:llama3.2
```

## What I learned

- A Gradio chat function is a generator that yields the whole reply so far, not the new piece.
- The system prompt is passed in on every turn as an extra input, so editing it changes the next reply.
- One converter at the boundary hides the differences between Gradio's history formats; the logic stays testable without any UI library.
- Errors belong inside the chat: keep the partial reply and show the error under it.

More detail: [days/day06_chat_ui/README.md](../days/day06_chat_ui/README.md)
