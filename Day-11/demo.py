"""Meeting minutes from a transcript. Usage: python demo.py [--live PROVIDER]

No arguments: offline. A stand-in speech-to-text function "hears" an invented stand-up, and the model's replies
are written into this file, so the output shows the plumbing, not what a model would really write.
--live PROVIDER: send the same transcript to a real model (ollama, openai, openrouter or gemini; set
<PROVIDER>_MODEL and the API key as for Day 1).
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.llm.client import ChatClient, LLMError, fake_transport
from genai30.meeting import (MinutesError, generate_minutes, read_transcript, split_transcript, to_markdown)

TRANSCRIPT = """Asha: Morning. Two things today, the release date and the flaky login test.
Ravi: The login test failed twice yesterday. I think it is the test data, not the code.
Asha: Can we still release on Friday?
Meena: Yes, if the test is fixed by Wednesday.
Asha: Then we release on Friday. Ravi, you take the test.
Ravi: Fine. I will fix it by Wednesday.
Meena: Who is on call over the weekend? I do not know yet."""

CANNED = json.dumps({
    "title": "Release stand-up",
    "summary": "The team will release on Friday if the flaky login test is fixed by Wednesday.",
    "attendees": ["Asha", "Ravi", "Meena"],
    "topics": ["Release date", "Flaky login test"],
    "decisions": ["Release on Friday"],
    "action_items": [{"task": "Fix the flaky login test", "owner": "Ravi", "due": "Wednesday"}],
    "open_questions": ["Who is on call over the weekend?"],
})


def stand_in_transcriber(path: Path) -> str:
    return TRANSCRIPT


def main() -> int:
    live = sys.argv[sys.argv.index("--live") + 1] if "--live" in sys.argv[:-1] else None
    try:
        client = ChatClient(live) if live else ChatClient("ollama", transport=fake_transport(CANNED))
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / "standup.wav"
            audio.write_bytes(b"placeholder, the stand-in never reads it")
            text = read_transcript(audio, stand_in_transcriber)
        print(f"== Transcript: {len(text.splitlines())} lines, {len(text)} characters ==")
        print(f"At 200 characters per request it would go in {len(split_transcript(text, 200))} parts.\n")
        print(to_markdown(generate_minutes(text, client, temperature=0)), end="")
    except (LLMError, MinutesError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
