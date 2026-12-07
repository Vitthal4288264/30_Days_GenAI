# Day 11: Meeting-minutes generator

A self-contained snapshot. This is a new feature that does not extend Day 10's `hf` code, so nothing is carried forward from Day 10. The one borrowed file is the Day 1 chat client (`llm/client.py`, with a short `llm/__init__.py`), which the minutes command and the tests call. Nothing here needs `pip install`.

## What was built

- `src/genai30/meeting/minutes.py` (152 lines, standard library only): JSON prompt, checked parsing, splitting and merging long transcripts, one retry, markdown output
- `src/genai30/meeting/transcribe.py` (85 lines): pluggable transcriber and a lazy local Whisper one
- `src/genai30/meeting/__main__.py` (59 lines): `python -m genai30.meeting <transcript or audio>`
- `tests/test_day11_meeting_minutes.py`: 58 tests

## How to run

```bash
# from the repository root
pytest Day-11          # 58 tests; 3 are skipped without torch, transformers and ffmpeg

python Day-11/demo.py  # offline demo with a stand-in transcriber and canned model reply
cd Day-11/src && python -m genai30.meeting ../../standup.txt     # needs a model, for example a local Ollama

# audio: pip install -e .[hf], install ffmpeg, then add --whisper-model <hub id or folder>
```

## What I learned

- Keeping speech to text as a plain function makes the rest testable without audio libraries.
- A model asked for JSON still needs its reply checked, and the error is useful feedback for a retry.
- Merging the minutes of several parts is harder than splitting the transcript.

More detail: [days/day11_meeting_minutes/README.md](../days/day11_meeting_minutes/README.md)
