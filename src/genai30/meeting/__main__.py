"""Command line: ``python -m genai30.meeting standup.txt`` or an audio file with ``--whisper-model``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

from genai30.llm.client import PROVIDERS, ChatClient, LLMError

from .minutes import MinutesError, generate_minutes, to_markdown
from .transcribe import Transcriber, is_audio, read_transcript, whisper_transcriber


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m genai30.meeting", description="Write minutes for a meeting.")
    parser.add_argument("source", help="a text transcript, an audio file, or - to read a transcript from stdin")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="ollama")
    parser.add_argument("--model", help="chat model (else <PROVIDER>_MODEL, else the provider default)")
    parser.add_argument("--whisper-model", help="speech model for audio files (else WHISPER_MODEL)")
    parser.add_argument("--language", help="spoken language for Whisper, such as en or kn")
    parser.add_argument("--max-chars", type=int, default=12000, help="longest part sent in one request")
    parser.add_argument("--json", action="store_true", help="print JSON instead of markdown")
    parser.add_argument("--out", help="write the minutes to this file")
    parser.add_argument("--save-transcript", help="also write the transcript text to this file")
    return parser


def main(argv: Sequence[str] | None = None, client_factory: Callable = ChatClient,
         transcriber: Transcriber | None = None) -> int:
    """The chat client is built first, so a missing model or key fails before slow transcription starts."""
    args = _parser().parse_args(argv)
    try:
        client = client_factory(args.provider, model=args.model)
        if args.source == "-":
            text = sys.stdin.read()
        else:
            if transcriber is None and is_audio(args.source):
                transcriber = whisper_transcriber(args.whisper_model, args.language)
            text = read_transcript(args.source, transcriber)
        if args.save_transcript:
            Path(args.save_transcript).write_text(text + "\n", "utf-8")
        minutes = generate_minutes(text, client, max_chars=args.max_chars)
        output = (json.dumps(minutes.to_dict(), ensure_ascii=False, indent=2) + "\n"
                  if args.json else to_markdown(minutes))
        if args.out:
            Path(args.out).write_text(output, "utf-8")
        else:
            print(output, end="")
    except (LLMError, MinutesError, OSError, UnicodeError) as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
