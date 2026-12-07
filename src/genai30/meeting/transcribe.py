"""Day 11: pluggable transcription. A transcriber is any function from an audio path to text.

``whisper_transcriber`` runs a local Whisper model through Hugging Face and imports ``transformers`` only
when the first file is transcribed, so everything else works without it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from .minutes import MinutesError

Transcriber = Callable[[Path], str]
AUDIO_SUFFIXES = frozenset({".aac", ".flac", ".m4a", ".mp3", ".mp4", ".ogg", ".opus", ".wav", ".webm"})


class TranscribeError(MinutesError):
    """Audio could not be turned into text."""


def is_audio(path: str | Path) -> bool:
    return Path(path).suffix.lower() in AUDIO_SUFFIXES


def read_transcript(path: str | Path, transcriber: Transcriber | None = None) -> str:
    """Text files are read as UTF-8; audio files go through ``transcriber``."""
    path = Path(path)
    if not path.is_file():
        raise TranscribeError(f"no such file: {path}")
    if not is_audio(path):
        try:
            text = path.read_text("utf-8-sig")
        except UnicodeError as err:
            raise TranscribeError(f"{path} is not UTF-8 text") from err
    elif transcriber is None:
        raise TranscribeError(f"{path.name} is audio: pass a transcriber (on the command line, --whisper-model)")
    else:
        text = transcriber(path)
    if not text.strip():
        raise TranscribeError(f"no text in {path.name}")
    return text.strip()


def segments_to_text(result: dict) -> str:
    """One line per Whisper segment, so long transcripts can be split between sentences."""
    lines = [chunk["text"].strip() for chunk in result.get("chunks") or []]
    return "\n".join(line for line in lines if line) or str(result.get("text", "")).strip()


def load_pipeline(model: str) -> Callable:
    try:
        import torch  # noqa: F401  (transformers imports without it, but cannot run a model)
        import transformers
    except ImportError as err:
        raise TranscribeError("local Whisper needs extra libraries: pip install -e .[hf]") from err
    try:
        return transformers.pipeline("automatic-speech-recognition", model=model)
    except (ImportError, OSError, ValueError) as err:
        raise TranscribeError(f"could not load the speech model {model}: {err}") from err


def whisper_transcriber(model: str | None = None, language: str | None = None,
                        loader: Callable[[str], Callable] = load_pipeline) -> Transcriber:
    """A transcriber backed by ``model`` (or WHISPER_MODEL): a Hub id or a local folder.

    The model is loaded on first use and kept. Reading audio files needs the ``ffmpeg`` program.
    """
    name = model or os.environ.get("WHISPER_MODEL")
    if not name:
        raise TranscribeError("no speech model: pass model= or set WHISPER_MODEL")
    loaded: list[Callable] = []

    def transcribe(path: Path) -> str:
        if not loaded:
            loaded.append(loader(name))
        # timestamps give one line per segment, and Whisper uses them to move through audio longer than 30 seconds
        extra = {"generate_kwargs": {"language": language}} if language else {}
        try:
            return segments_to_text(loaded[0](str(path), return_timestamps=True, **extra))
        except (OSError, RuntimeError, ValueError) as err:
            raise TranscribeError(f"could not transcribe {Path(path).name}: {err}") from err

    return transcribe
