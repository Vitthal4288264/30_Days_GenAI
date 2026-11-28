"""Ask a model one question. Usage: python demo.py "question" [provider]

Runs from this folder without installing anything (it uses the local src/ copy).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.llm.client import ChatClient, LLMError, fake_transport

question = sys.argv[1] if len(sys.argv) > 1 else "Say hello in one sentence."
provider = sys.argv[2] if len(sys.argv) > 2 else "ollama"

try:
    print(ChatClient(provider).ask(question, system="You are a concise assistant."))
except LLMError as err:
    print(f"[offline fallback] {err}")
    print(ChatClient("ollama", transport=fake_transport("(fake reply)")).ask(question))
