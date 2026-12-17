"""Day 21: build the JSONL input files that batch LLM APIs take. Standard library only.

One line is one request: ``{"custom_id", "method", "url", "body"}``, the shape OpenAI and Groq document.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from ..curation.pipeline import write_jsonl

CHAT_URL = "/v1/chat/completions"
# Per input file, as OpenAI and Groq documented them in December 2026. Check your provider.
MAX_REQUESTS = 50_000
MAX_BYTES = 200_000_000


def build_requests(records: Iterable[str | Mapping], model: str, *, system: str | None = None,
                   text_field: str = "prompt", id_field: str = "id", url: str = CHAT_URL,
                   options: Mapping | None = None) -> list[dict]:
    """One chat request per prompt. A record is a string, or a dict with the prompt and maybe an id."""
    if not model:
        raise ValueError("a model name is required")
    options = dict(options or {})
    if {"model", "messages"} & options.keys():
        raise ValueError("options must not set model or messages")
    requests = []
    for number, record in enumerate(records, 1):
        record = {text_field: record} if isinstance(record, str) else record
        prompt = record.get(text_field)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"record {number}: '{text_field}' must be a non-empty string")
        custom_id = record.get(id_field)
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        requests.append({
            "custom_id": f"req-{number:06d}" if custom_id is None else str(custom_id),
            "method": "POST",
            "url": url,
            "body": {**options, "model": model, "messages": messages},
        })
    return requests


def validate(requests: Sequence[Mapping]) -> None:
    """Fail here, on your machine, instead of after the upload."""
    if not requests:
        raise ValueError("there are no requests")
    seen, urls, models = set(), set(), set()
    for number, request in enumerate(requests, 1):
        custom_id, url, body = request.get("custom_id"), request.get("url"), request.get("body")
        if not isinstance(custom_id, str) or not custom_id:
            raise ValueError(f"request {number}: custom_id must be a non-empty string")
        if custom_id in seen:
            raise ValueError(f"request {number}: custom_id '{custom_id}' is used twice")
        if request.get("method") != "POST" or not isinstance(url, str) or not isinstance(body, Mapping):
            raise ValueError(f"request {number}: needs method POST, a url and a body")
        if not isinstance(body.get("model"), str) or not body["model"]:
            raise ValueError(f"request {number}: the body has no model")
        seen.add(custom_id)
        urls.add(url)
        models.add(body["model"])
    if len(urls) > 1:
        raise ValueError(f"a batch has one endpoint, got {sorted(urls)}")
    if len(models) > 1:
        raise ValueError(f"use one model per batch file, got {sorted(models)}")


def split_batches(requests: Sequence[Mapping], max_requests: int = MAX_REQUESTS,
                  max_bytes: int = MAX_BYTES) -> list[list[Mapping]]:
    """Validate, then cut into files that stay under both limits, keeping the order."""
    if max_requests < 1 or max_bytes < 1:
        raise ValueError("limits must be positive")
    validate(requests)
    parts: list[list[Mapping]] = []
    size = 0
    for request in requests:
        # the same encoding write_jsonl uses, so the byte count is the file size
        length = len((json.dumps(request, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        if length > max_bytes:
            raise ValueError(f"'{request['custom_id']}' alone is {length} bytes, over the {max_bytes} limit")
        if not parts or len(parts[-1]) >= max_requests or size + length > max_bytes:
            parts.append([])
            size = 0
        parts[-1].append(request)
        size += length
    return parts


def write_batches(folder: str | Path, requests: Sequence[Mapping], max_requests: int = MAX_REQUESTS,
                  max_bytes: int = MAX_BYTES) -> list[Path]:
    """Write ``part-001.jsonl`` and so on. Nothing is written if any request is bad."""
    folder = Path(folder)
    parts = split_batches(requests, max_requests, max_bytes)
    if any(folder.glob("part-*.jsonl")):
        # a leftover part from an earlier build would be uploaded, and billed, by mistake
        raise ValueError(f"{folder} already holds part files, use an empty folder")
    paths = [folder / f"part-{number:03d}.jsonl" for number in range(1, len(parts) + 1)]
    for path, part in zip(paths, parts):
        write_jsonl(path, part)
    return paths
