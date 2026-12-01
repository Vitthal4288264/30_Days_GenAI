"""Multi-model arena. Usage: python demo.py [--chat] ["question" provider[:model] ...]

With no arguments it runs fully offline: three scripted fake models answer one question, the table
shows their (made-up) latencies, then two fake models talk to each other.
With a question and model specs it asks real models and prints the same table, for example:
    python demo.py "Explain tokens in two sentences." ollama:llama3.2 openrouter:some/model
Add --chat to let the first two models talk after the table (needs two or more specs).
Real models need keys in the environment (OPENAI_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY) and a
model, given as provider:model or through <PROVIDER>_MODEL. Ollama needs a local server.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.llm.arena import Speaker, clients_from_specs, converse, format_table, run_arena
from genai30.llm.client import ChatClient, LLMError

QUESTION = "In two sentences: why do language models split text into tokens?"
OPENING = "Hi! I think the best way to understand an LLM is to build a tiny one from scratch."
SYSTEMS = (
    "You are a cheerful debater. Reply in at most two sentences.",
    "You are a polite skeptic. Reply in at most two sentences.",
)


def fake(replies, delay=0.0, error=None):
    """A transport that waits, then raises ``error`` or returns the next scripted reply."""
    replies, calls = list(replies), []

    def transport(url, headers, payload):
        time.sleep(delay)
        calls.append(payload)
        if error:
            raise error
        return {"choices": [{"message": {"role": "assistant", "content": replies[len(calls) - 1]}}]}

    return transport


def offline_clients():
    models = {
        "small-and-quick": fake(["Models read numbers, so text is cut into pieces that map to ids."], 0.05),
        "big-and-careful": fake(
            ["Neural networks only handle numbers, so the text is first split into tokens, chunks of "
             "characters that each map to an id. Common chunks become single tokens, which keeps sequences short."],
            0.25,
        ),
        "rate-limited": fake([], 0.1, error=LLMError("HTTP 429: rate limit exceeded")),
    }
    return {label: ChatClient("ollama", model=label, transport=t) for label, t in models.items()}


def offline_speakers():
    lines_a = ["Enough for the mechanics: a tokenizer, attention and a training loop.", "Agreed, and being honest about those limits is half the lesson."]
    lines_b = ["Maybe, but is that enough to learn how real models behave?", "Fair, as long as we stay honest about its limits."]
    a = ChatClient("ollama", model="fake-a", transport=fake(lines_a))
    b = ChatClient("ollama", model="fake-b", transport=fake(lines_b))
    return Speaker("optimist", a, SYSTEMS[0]), Speaker("skeptic", b, SYSTEMS[1])


def main(argv):
    chat = "--chat" in argv
    args = [a for a in argv if a != "--chat"]
    if not args:
        prompt, clients, chat = QUESTION, offline_clients(), True
        speakers = offline_speakers()
    else:
        if len(args) < 2 or (chat and len(args) < 3):
            print(__doc__, file=sys.stderr)
            return 2
        prompt, specs = args[0], args[1:]
        try:
            clients = clients_from_specs(specs)
        except (LLMError, ValueError) as err:
            print(f"failed: {err}", file=sys.stderr)
            return 1
        speakers = tuple(Speaker(label, clients[label], system) for label, system in zip(specs, SYSTEMS))

    print(f"Question: {prompt}\n")
    results = run_arena(prompt, clients, system="Answer in two sentences.")
    print(format_table(results, max_answer=48))
    for r in results:
        print(f"\n--- {r.label} ({r.seconds:.2f}s) ---\n{r.answer if r.ok else 'ERROR: ' + r.error}")

    if chat:
        print("\n=== The first two models talk ===")
        try:
            for turn in converse(*speakers, OPENING, turns=4):
                print(f"\n{turn.speaker}: {turn.text}", flush=True)
        except LLMError as err:
            print(f"\nchat stopped: {err}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
