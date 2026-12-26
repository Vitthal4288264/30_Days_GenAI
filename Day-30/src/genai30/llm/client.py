"""Day 1: a tiny OpenAI-compatible chat client.

Works with any server that speaks the ``/chat/completions`` protocol: OpenAI,
Ollama, OpenRouter, Gemini's OpenAI-compatible endpoint, and so on. Only the
standard library is used, and an injectable transport keeps tests offline.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

Message = dict[str, str]
# (url, headers, payload) -> parsed JSON response
Transport = Callable[[str, dict[str, str], dict], dict]


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key_env: str | None  # None means no key is needed (local servers)
    default_model: str | None = None


PROVIDERS: dict[str, Provider] = {
    "openai": Provider("openai", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "ollama": Provider("ollama", "http://localhost:11434/v1", None, "llama3.2"),
    "openrouter": Provider("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "gemini": Provider(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
    ),
}


class LLMError(RuntimeError):
    """Raised for configuration problems and error responses."""


def http_transport(url: str, headers: dict[str, str], payload: dict) -> dict:
    """POST JSON with urllib and return the decoded JSON body."""
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as err:
        raise LLMError(f"{url} returned HTTP {err.code}: {err.read().decode(errors='replace')[:300]}") from err
    except urllib.error.URLError as err:
        raise LLMError(f"could not reach {url}: {err.reason}") from err


def fake_transport(reply: str = "ok") -> Transport:
    """A transport that never touches the network; handy for tests and demos."""

    def transport(url: str, headers: dict[str, str], payload: dict) -> dict:
        return {"choices": [{"message": {"role": "assistant", "content": reply}}]}

    return transport


class ChatClient:
    def __init__(
        self,
        provider: str = "ollama",
        model: str | None = None,
        api_key: str | None = None,
        transport: Transport | None = None,
    ) -> None:
        if provider not in PROVIDERS:
            raise LLMError(f"unknown provider '{provider}', choose from {sorted(PROVIDERS)}")
        self.provider = PROVIDERS[provider]
        self.model = model or os.environ.get(f"{provider.upper()}_MODEL") or self.provider.default_model
        if not self.model:
            raise LLMError(f"no model for '{provider}': pass model= or set {provider.upper()}_MODEL")
        self.api_key = api_key
        if self.api_key is None and self.provider.api_key_env:
            self.api_key = os.environ.get(self.provider.api_key_env)
        if self.provider.api_key_env and not self.api_key and transport is None:
            raise LLMError(f"missing API key: set {self.provider.api_key_env}")
        self.transport = transport or http_transport

    def chat(self, messages: list[Message], **options: object) -> str:
        """Send a full message list and return the assistant's text."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "messages": messages, **options}
        data = self.transport(f"{self.provider.base_url}/chat/completions", headers, payload)
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as err:
            raise LLMError(f"unexpected response shape: {str(data)[:200]}") from err

    def ask(self, user: str, system: str | None = None, **options: object) -> str:
        """Convenience wrapper: one system prompt (optional) plus one user prompt."""
        messages: list[Message] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        return self.chat(messages, **options)
