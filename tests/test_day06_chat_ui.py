import copy
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

from genai30.llm.client import LLMError
from genai30.llm.stream import StreamingClient, fake_stream_transport
from genai30.llm.tokens import count_messages
from genai30.ui.chat import (
    DEFAULT_SYSTEM,
    build_app,
    build_messages,
    history_to_messages,
    make_chat_fn,
    stream_chat,
)

SRC = Path(__file__).resolve().parents[1] / "src"


def recorded(chunks):
    """A streaming transport that replays ``chunks`` and keeps every payload it was sent."""
    inner, seen = fake_stream_transport(chunks), []

    def transport(url, headers, payload):
        seen.append(payload)
        return inner(url, headers, payload)

    transport.seen = seen
    return transport


def breaking(chunks, error):
    """A streaming transport that sends ``chunks`` and then fails, like a dropped connection."""
    inner = fake_stream_transport(chunks)

    def transport(url, headers, payload):
        for line in inner(url, headers, payload):
            if line == "data: [DONE]":
                raise error
            yield line

    return transport


def client_for(transport):
    return StreamingClient("ollama", model="test-model", stream_transport=transport)


# --- history_to_messages ---------------------------------------------------------------------------------------


def test_messages_format_is_kept():
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert history_to_messages(history) == history


def test_extra_keys_are_dropped():
    history = [{"role": "assistant", "content": "x", "metadata": None, "options": None}]
    assert history_to_messages(history) == [{"role": "assistant", "content": "x"}]


def test_old_pair_format_is_converted_and_none_is_skipped():
    history = [["hi", "hello"], ["bye", None]]
    assert history_to_messages(history) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "bye"},
    ]


def test_content_blocks_are_joined_and_files_ignored():
    blocks = [{"type": "text", "text": "look "}, {"type": "file", "file": {"path": "a.png"}}, {"type": "text", "text": "here"}]
    assert history_to_messages([{"role": "user", "content": blocks}]) == [{"role": "user", "content": "look here"}]


def test_empty_and_unknown_entries_are_skipped():
    history = [{"role": "system", "content": "no"}, {"role": "user", "content": ""}, {"role": "tool", "content": "x"}]
    assert history_to_messages(history) == []
    assert history_to_messages(None) == []


# --- build_messages --------------------------------------------------------------------------------------------


def test_system_prompt_comes_first_and_new_message_last():
    messages = build_messages("question", [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], "Be brief.")
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[0]["content"] == "Be brief."
    assert messages[-1] == {"role": "user", "content": "question"}


@pytest.mark.parametrize("blank", ["", "   \n", None])
def test_blank_system_prompt_is_left_out(blank):
    assert [m["role"] for m in build_messages("hi", [], blank)] == ["user"]


def test_default_system_prompt_is_used():
    assert build_messages("hi", [])[0] == {"role": "system", "content": DEFAULT_SYSTEM}


def test_budget_drops_old_turns_but_keeps_system_and_newest():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"message number {i} " * 6} for i in range(10)]
    full = build_messages("the new question", history, "Be brief.")
    trimmed = build_messages("the new question", history, "Be brief.", max_input_tokens=80)
    assert len(trimmed) < len(full)
    assert trimmed[0]["role"] == "system" and trimmed[-1]["content"] == "the new question"
    assert count_messages(trimmed, reply_priming=0) <= 80
    assert trimmed[1:-1] == history[len(history) - (len(trimmed) - 2):]  # the newest turns survive, in order


# --- stream_chat -----------------------------------------------------------------------------------------------


def test_yields_the_whole_reply_so_far_each_time():
    client = client_for(recorded(["Hel", "lo", " wor", "ld"]))
    assert list(stream_chat(client, "hi", [])) == ["Hel", "Hello", "Hello wor", "Hello world"]


def test_request_is_streaming_and_carries_system_history_and_options():
    transport = recorded(["ok"])
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "answer"}]
    list(stream_chat(client_for(transport), "next", history, "You are a pirate.", temperature=0.2))
    payload = transport.seen[0]
    assert payload["stream"] is True and payload["temperature"] == 0.2 and payload["model"] == "test-model"
    assert [m["content"] for m in payload["messages"]] == ["You are a pirate.", "earlier", "answer", "next"]


def test_a_new_system_prompt_applies_to_the_next_turn():
    transport = recorded(["ok"])
    client = client_for(transport)
    list(stream_chat(client, "one", [], "Persona A"))
    list(stream_chat(client, "two", [], "Persona B"))
    assert [p["messages"][0]["content"] for p in transport.seen] == ["Persona A", "Persona B"]


def test_nothing_is_sent_until_the_first_piece_is_asked_for():
    transport = recorded(["a", "b"])
    gen = stream_chat(client_for(transport), "hi", [])
    assert transport.seen == []
    next(gen)
    assert len(transport.seen) == 1


def test_history_is_not_modified():
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    before = copy.deepcopy(history)
    list(stream_chat(client_for(recorded(["ok"])), "c", history))
    assert history == before


def test_error_midway_keeps_the_partial_reply():
    client = client_for(breaking(["Hel", "lo"], LLMError("connection dropped")))
    assert list(stream_chat(client, "hi", [])) == ["Hel", "Hello", "Hello\n\n[error] connection dropped"]


def test_error_before_the_first_piece_becomes_a_message():
    client = client_for(breaking([], LLMError("HTTP 401: bad key")))
    assert list(stream_chat(client, "hi", [])) == ["[error] HTTP 401: bad key"]


def test_unexpected_errors_are_not_swallowed():
    def transport(url, headers, payload):
        raise KeyError("programming error")
        yield  # pragma: no cover

    with pytest.raises(KeyError):
        list(stream_chat(client_for(transport), "hi", []))


def test_empty_message_gets_a_hint_and_no_call():
    transport = recorded(["never"])
    assert list(stream_chat(client_for(transport), "   ", [])) == ["Please type a message."]
    assert transport.seen == []


def test_empty_reply_is_reported():
    assert list(stream_chat(client_for(recorded([])), "hi", [])) == ["[the model sent an empty reply]"]


def test_message_too_big_for_the_budget_is_an_error_message_not_a_crash():
    transport = recorded(["never"])
    out = list(stream_chat(client_for(transport), "word " * 200, [], max_input_tokens=10))
    assert len(out) == 1 and out[0].startswith("[error]")
    assert transport.seen == []


# --- make_chat_fn and the UI ----------------------------------------------------------------------------------


def test_chat_fn_has_the_shape_chatinterface_expects():
    transport = recorded(["ok"])
    fn = make_chat_fn(client_for(transport), temperature=0)
    assert inspect.isgeneratorfunction(fn)
    assert list(inspect.signature(fn).parameters) == ["message", "history", "system"]
    assert list(fn("hi", [])) == ["ok"]  # system falls back to the default
    assert list(fn("hi", [], "Be a poet")) == ["ok"]
    assert [p["messages"][0]["content"] for p in transport.seen] == [DEFAULT_SYSTEM, "Be a poet"]
    assert all(p["temperature"] == 0 for p in transport.seen)


def test_budget_setting_reaches_the_chat_fn():
    transport = recorded(["ok"])
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": "filler text " * 20} for i in range(8)]
    list(make_chat_fn(client_for(transport), max_input_tokens=100)("question", history, "sys"))
    assert len(transport.seen[0]["messages"]) < len(history) + 2


def test_importing_the_module_does_not_import_gradio():
    code = "import sys; import genai30.ui.chat; sys.exit(1 if 'gradio' in sys.modules else 0)"
    done = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": str(SRC)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_build_app_explains_a_missing_gradio(monkeypatch):
    monkeypatch.setitem(sys.modules, "gradio", None)  # makes "import gradio" raise ImportError
    with pytest.raises(ImportError, match="pip install gradio"):
        build_app(client_for(recorded(["ok"])))


def test_build_app_makes_a_chat_interface_with_an_editable_system_prompt():
    gr = pytest.importorskip("gradio")
    app = build_app(client_for(recorded(["ok"])), system="Be a pirate.", title="Pirate chat")
    assert isinstance(app, gr.ChatInterface)
    assert app.title == "Pirate chat"
    [box] = app.additional_inputs
    assert box.label == "System prompt" and box.value == "Be a pirate."
