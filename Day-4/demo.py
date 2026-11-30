"""Two-step brochure generator. Usage: python demo.py [url] [provider]

With no arguments it runs fully offline: a built-in sample site and a scripted fake model.
With a URL it fetches the real site and calls a real model: a local Ollama server by default,
or openai / openrouter / gemini with the matching API key in the environment.
Progress notes go to stderr, the brochure streams to stdout.
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.llm.client import LLMError, fake_transport
from genai30.llm.stream import StreamingClient, fake_stream_transport
from genai30.web.brochure import stream_brochure
from genai30.web.summarizer import FetchError

SITE = {
    "https://acme.example/": (
        "<title>Acme Rockets</title><h1>Acme Rockets</h1><p>Small rockets for small satellites.</p>"
        '<a href="/about">About us</a> <a href="/careers">Join us</a> <a href="/privacy">Privacy</a>'
        '<a href="https://twitter.com/acme">Follow us</a>'
    ),
    "https://acme.example/about": "<h1>About</h1><p>Founded in 2012 by two engineers. 40 launches so far.</p>",
    "https://acme.example/careers": "<h1>Careers</h1><p>We are hiring pilots, welders and a cook.</p>",
}
# What a model might reply in step 1. The last entry is made up, and the brochure code drops it.
FAKE_CHOICE = json.dumps(
    {
        "links": [
            {"type": "about page", "url": "https://acme.example/about"},
            {"type": "careers page", "url": "https://acme.example/careers"},
            {"type": "pricing page", "url": "https://acme.example/pricing"},
        ]
    }
)
FAKE_BROCHURE = (
    "# Acme Rockets\n\nSmall rockets for small satellites, built by a team that has flown 40 launches "
    "since it was founded in 2012.\n\n## Join us\n\nWe are hiring pilots, welders and a cook.\n"
)


def offline_fetch(url: str) -> str:
    if url not in SITE:
        raise FetchError(f"{url}: not part of the offline sample site")
    return SITE[url]


def offline_client() -> StreamingClient:
    chunks = re.findall(r"\S+\s*", FAKE_BROCHURE)  # word by word, whitespace kept, so they join back exactly
    pause = 0.03 if sys.stdout.isatty() else 0  # slow down only when a person is watching

    def slow(transport):
        def wrapped(*args):
            for line in transport(*args):
                time.sleep(pause)
                yield line

        return wrapped

    return StreamingClient(
        "ollama", transport=fake_transport(FAKE_CHOICE), stream_transport=slow(fake_stream_transport(chunks))
    )


def main(argv: list[str]) -> int:
    if argv:
        from genai30.web.summarizer import fetch_html

        url, fetcher, client = argv[0], fetch_html, StreamingClient(argv[1] if len(argv) > 1 else "ollama")
    else:
        url, fetcher, client = "https://acme.example/", offline_fetch, offline_client()
    try:
        for piece in stream_brochure(url, client, fetcher=fetcher, log=lambda note: print(f"[step] {note}", file=sys.stderr)):
            print(piece, end="", flush=True)
    except (FetchError, LLMError, ValueError) as err:
        print(f"\nfailed: {err}", file=sys.stderr)
        return 1
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
