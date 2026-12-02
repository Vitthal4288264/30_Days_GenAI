"""Streaming chat UI. Usage: python demo.py [--ui] [provider[:model]]

No arguments: an offline terminal demo. A scripted fake model streams two replies and the demo prints the
values that stream_chat yields, to show that each one is the whole reply so far (what Gradio expects).
--ui: open the Gradio chat app in your browser (needs `pip install gradio`). Without a model it uses the same
offline fake model, which echoes your message and the start of the system prompt, so you can edit the system
prompt in the page and watch the next reply change.
provider[:model]: use a real model instead (keys come from OPENAI_API_KEY, OPENROUTER_API_KEY or
GEMINI_API_KEY; ollama needs a local server). The model comes from the spec or from <PROVIDER>_MODEL.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.llm.client import LLMError
from genai30.llm.stream import StreamingClient
from genai30.ui.chat import build_app, stream_chat

TURNS = [
    ("You are a pirate. Be brief.", "Hello there"),
    ("You are a poet. Use rhyme.", "What is a token?"),
]


def echo_transport(delay=0.0):
    """A fake streaming model with no network: it says which system prompt and how much history it was sent."""

    def transport(url, headers, payload):
        messages = payload["messages"]
        system = next((m["content"] for m in messages if m["role"] == "system"), "no system prompt")
        earlier = sum(m["role"] != "system" for m in messages) - 1
        words = f'[{system[:28]}] You said: "{messages[-1]["content"]}". Earlier messages I can see: {earlier}.'.split(" ")
        for i, word in enumerate(words):
            time.sleep(delay)
            yield "data: " + json.dumps({"choices": [{"delta": {"content": word if i == 0 else " " + word}}]})
            yield ""
        yield "data: [DONE]"

    return transport


def terminal_demo(client):
    history = []
    for system, user in TURNS:
        print(f"system: {system}\nuser:   {user}")
        steps = list(stream_chat(client, user, history, system))
        for i, step in enumerate(steps[:3], 1):
            print(f"  yield {i}: {step}")
        print(f"  ... {len(steps)} yields in total, the last one is the full reply:\n  {steps[-1]}\n")
        history += [{"role": "user", "content": user}, {"role": "assistant", "content": steps[-1]}]


def main(argv):
    ui = "--ui" in argv
    args = [a for a in argv if a != "--ui"]
    if len(args) > 1:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        if args:
            provider, _, model = args[0].partition(":")
            client = StreamingClient(provider, model=model or None)
        else:
            client = StreamingClient("ollama", model="offline-echo", stream_transport=echo_transport(0.04 if ui else 0))
        if ui:
            build_app(client).launch()
        else:
            terminal_demo(client)
    except (LLMError, ImportError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
