# Day 6: Gradio streaming chat UI with a system prompt

**Course link:** Week 2, Days 2-3 (building chat UIs with Gradio, streaming replies into them, and steering the model with a system prompt).

## What I built

One standard-library module, `src/genai30/ui/chat.py` (124 lines), on top of the Day 4 `StreamingClient`. The chat logic is plain Python. Gradio is imported only inside `build_app`, so everything else (and all but one of the tests) runs without it.

- `history_to_messages(history)` turns whatever Gradio hands over into chat messages. It accepts the messages format (dicts with `role` and `content`), the older `[user, bot]` pairs, and the content-block lists newer versions use (`[{"type": "text", "text": ...}]`). It keeps only `role` and `content`, joins the text blocks, and skips files, empty cells and unknown roles.
- `build_messages(message, history, system, max_input_tokens=None)` puts the system prompt first (left out when blank), then the history, then the new message. With a budget it calls the Day 3 `trim_history`, which keeps the system prompt and the newest turns.
- `stream_chat(client, message, history, system, ...)` is a generator that yields the **whole reply so far** after every streamed piece, which is what Gradio expects. Problems become chat text instead of exceptions: a dropped connection keeps the partial reply and adds `[error] ...` under it, a bad key or an oversized message shows the error, an empty message gets a hint without calling the model, and an empty reply is reported. Programming errors still raise.
- `make_chat_fn(client, max_input_tokens=None, **options)` binds a client and settings into the `fn(message, history, system)` shape.
- `build_app(client, system=..., title=...)` returns a `gr.ChatInterface` whose accordion holds an editable **System prompt** box. The box is passed to the function as an extra input on every turn, so a change applies from the next message on. It passes `type="messages"` only on Gradio versions that still have that argument.

27 new tests, all offline: cumulative yields, the exact request payload (stream flag, options, system prompt, history), laziness, a changed system prompt, no mutation of the history, mid-stream and first-chunk errors, token budgets, all three history shapes, the chat function's signature, a subprocess check that importing the module does not import Gradio, the helpful error when Gradio is missing, and (skipped without Gradio) that `build_app` makes a `ChatInterface` with the system box.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day06_chat_ui.py

# offline terminal demo: a fake model streams two replies, and the cumulative yields are printed
python days/day06_chat_ui/demo.py

# the real UI in your browser (pip install gradio, or pip install -e .[ui]); offline echo model by default
python days/day06_chat_ui/demo.py --ui
python days/day06_chat_ui/demo.py --ui ollama:llama3.2     # or openai:<model>, openrouter:<model>, gemini:<model>
```

In code:

```python
from genai30.llm import StreamingClient
from genai30.ui import build_app

client = StreamingClient("ollama", model="llama3.2")
build_app(client, system="You are a pirate. Be brief.").launch()
```

I also ran the offline app once on Gradio 6.33 and called it through `gradio_client`. The system prompt typed in the page reached the model, and the reply arrived in 11 streamed steps. That check starts a server, so it is not part of the test suite. A self-contained snapshot of this day lives in [`Day-6/`](../../Day-6/README.md).

## What I learned

- A Gradio chat function is just `fn(message, history, *extra_inputs)`. If it is a generator, each yielded value replaces the reply shown so far, so it must yield the full text so far and not only the new piece. That is the one thing that is easy to get wrong.
- The system prompt is not part of Gradio's history. Passing it as an extra input and rebuilding the message list on every turn means an edit takes effect on the very next message, for the whole conversation.
- The shape of the history differs between Gradio versions (pairs, dicts, content blocks). One small converter at the boundary keeps the rest of the code on plain OpenAI-style messages, and the version differences stay in `build_app`.
- Keeping the logic in a generator that needs no UI makes the interesting parts (history conversion, errors, budgets) testable with a fake stream. The Gradio layer is a thin shell with one smoke test.
- A chat should fail inside the conversation. A stream that dies halfway is still useful, so the partial text stays and the error goes under it.
- Every turn resends the whole history, so long chats get slower and costlier. `max_input_tokens` plus the Day 3 `trim_history` bounds that, at the price of the model forgetting the oldest turns.
