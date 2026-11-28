import pytest

from genai30.llm.client import ChatClient, LLMError, fake_transport


def test_ask_builds_system_and_user_messages():
    seen = {}

    def spy(url, headers, payload):
        seen.update(url=url, headers=headers, payload=payload)
        return {"choices": [{"message": {"content": "hola"}}]}

    client = ChatClient("ollama", transport=spy)
    assert client.ask("Say hi in Spanish", system="You are a tutor") == "hola"
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    assert seen["payload"]["model"] == "llama3.2"
    assert seen["payload"]["messages"] == [
        {"role": "system", "content": "You are a tutor"},
        {"role": "user", "content": "Say hi in Spanish"},
    ]
    assert "Authorization" not in seen["headers"]


def test_options_are_passed_through():
    seen = {}

    def spy(url, headers, payload):
        seen.update(payload)
        return {"choices": [{"message": {"content": "x"}}]}

    ChatClient("ollama", transport=spy).ask("hi", temperature=0.2)
    assert seen["temperature"] == 0.2


def test_cloud_provider_needs_model_and_key(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="no model"):
        ChatClient("openai", api_key="k")
    with pytest.raises(LLMError, match="missing API key"):
        ChatClient("openai", model="m")


def test_api_key_is_sent_as_bearer_token():
    seen = {}

    def spy(url, headers, payload):
        seen.update(headers)
        return {"choices": [{"message": {"content": "x"}}]}

    ChatClient("openrouter", model="m", api_key="secret", transport=spy).ask("hi")
    assert seen["Authorization"] == "Bearer secret"


def test_unknown_provider_and_bad_response():
    with pytest.raises(LLMError, match="unknown provider"):
        ChatClient("nope")
    client = ChatClient("ollama", transport=lambda *a: {"error": "boom"})
    with pytest.raises(LLMError, match="unexpected response"):
        client.ask("hi")


def test_fake_transport_roundtrip():
    assert ChatClient("ollama", transport=fake_transport("pong")).ask("ping") == "pong"
