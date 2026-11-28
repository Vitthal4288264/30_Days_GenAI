"""Summarise a web page. Usage: python demo.py [url] [provider]

With no URL it summarises a built-in sample page using a fake model, fully offline.
Runs from this folder without installing anything (it uses the local src/ copy).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.llm.client import ChatClient, LLMError, fake_transport
from genai30.web.summarizer import FetchError, html_to_page, summarize_html, summarize_url

SAMPLE = "<title>Demo</title><nav>Home</nav><h1>Hello</h1><p>Tokens are chunks of text.</p><footer>(c)</footer>"

url = sys.argv[1] if len(sys.argv) > 1 else None
provider = sys.argv[2] if len(sys.argv) > 2 else "ollama"

try:
    if url is None:
        raise LLMError("no URL given")
    print(summarize_url(url, ChatClient(provider)))
except (LLMError, FetchError) as err:
    print(f"[offline fallback] {err}")
    print("--- cleaned text ---\n" + html_to_page(SAMPLE).text + "\n--- fake model reply ---")
    print(summarize_html(SAMPLE, ChatClient("ollama", transport=fake_transport("(fake summary)"))))
