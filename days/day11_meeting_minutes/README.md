# Day 11: Meeting-minutes generator

**Course link:** Week 3, Day 5 (meeting minutes with Whisper).

## What I built

A new package, `src/genai30/meeting/`, that uses the Day 1 `ChatClient`.

- `minutes.py` (152 lines): ask a model for JSON, check it, and build `Minutes` (title, summary, attendees, topics, decisions, action items with owner and due date, open questions). `to_markdown` renders them.
  - Long transcripts are cut at line breaks into parts (`--max-chars`, default 12000), one request each, and the results are merged.
  - A reply that cannot be read is sent back to the model with the reason, once by default.
- `transcribe.py` (85 lines): a transcriber is any function from an audio path to text. `whisper_transcriber` is one that runs a local Whisper model through Hugging Face; a cloud speech API can be plugged in the same way.
- `__main__.py` (59 lines): the command line, `python -m genai30.meeting`.

Details:

- The prompt tells the model not to invent names, owners or dates, and to treat the transcript as data, not instructions. That lowers the risk but guarantees nothing, so read the minutes before sending them.
- A wrong shape (for example a list of objects where strings belong) is an error, not silently dropped.
- Merging removes exact repeats, ignoring case. The same task worded differently in two parts, or with an owner in only one, appears twice. The summary of a long meeting is the part summaries joined, with no extra model call.
- The chat client is built before transcription starts, so a missing model name or key fails at once. `--save-transcript` keeps the text even if the model call fails.
- No model name is built in: the speech model comes from `--whisper-model` or `WHISPER_MODEL`.
- `torch` and `transformers` are imported only when audio is transcribed. Reading audio files also needs the `ffmpeg` program.

58 new tests. 55 are offline and run everywhere. 3 run the real Hugging Face speech pipeline on a tiny random Whisper model built on disk (with a 2 second and a 40 second tone), and are skipped without `torch`, `transformers` and `ffmpeg`. I ran all 58 with transformers 4.57.6 and 5.27.0.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day11_meeting_minutes.py
python days/day11_meeting_minutes/demo.py             # offline, with canned replies

python -m genai30.meeting standup.txt                  # local Ollama
python -m genai30.meeting standup.txt --json --out minutes.json

pip install -e .[hf]                                   # for audio; install ffmpeg as well
python -m genai30.meeting standup.mp3 --whisper-model <hub id or folder> --save-transcript standup.txt
```

In code:

```python
from genai30.llm.client import ChatClient
from genai30.meeting import generate_minutes, read_transcript, to_markdown, whisper_transcriber

text = read_transcript("standup.mp3", whisper_transcriber("<hub id or folder>"))
print(to_markdown(generate_minutes(text, ChatClient("ollama"), temperature=0)))
```

I did not run this day against a real chat model or a trained Whisper model, so I have not measured how good the minutes or the transcripts are. The tiny test model writes noise; it checks only that the calls work. Whisper also does not say who is speaking, so owners are found only when names are spoken. A self-contained snapshot lives in [`Day-11/`](../../Day-11/README.md).

## What I learned

- Speech to text and text to minutes are separate steps. Making the first one a plain function lets tests run without audio libraries and lets the model be swapped.
- Asking for JSON is not the same as getting it. The reply needs checking, and sending the error back is a cheap way to get a usable second try.
- Splitting a long input is easy; merging the answers is the part that loses meaning.
