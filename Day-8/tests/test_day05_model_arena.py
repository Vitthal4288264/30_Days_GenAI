import threading

import pytest

from genai30.llm import arena
from genai30.llm.arena import (
    Result,
    Speaker,
    Turn,
    clients_from_specs,
    converse,
    fastest,
    format_table,
    format_transcript,
    perspective,
    run_arena,
)
from genai30.llm.client import ChatClient, LLMError, fake_transport


def recorder(reply="ok"):
    """A transport that answers ``reply`` and keeps every payload it was sent."""
    seen = []

    def transport(url, headers, payload):
        seen.append(payload)
        return {"choices": [{"message": {"role": "assistant", "content": reply}}]}

    transport.seen = seen
    return transport


def scripted(replies):
    """A transport that returns the replies one after another and records the payloads."""
    replies, seen = list(replies), []

    def transport(url, headers, payload):
        seen.append(payload)
        return {"choices": [{"message": {"role": "assistant", "content": replies[len(seen) - 1]}}]}

    transport.seen = seen
    return transport


def failing(error):
    def transport(url, headers, payload):
        raise error

    return transport


def client(transport, model="m"):
    return ChatClient("ollama", model=model, transport=transport)


# ------------------------------------------------------------------ run_arena


def test_every_model_gets_the_same_prompt_and_results_keep_order():
    ta, tb = recorder("answer a"), recorder("answer b")
    clients = {"a": client(ta, "model-a"), "b": client(tb, "model-b")}
    results = run_arena("Why is the sky blue?", clients, system="Be brief.", temperature=0.2)
    assert [(r.label, r.model, r.answer, r.ok) for r in results] == [
        ("a", "model-a", "answer a", True),
        ("b", "model-b", "answer b", True),
    ]
    for transport, model in ((ta, "model-a"), (tb, "model-b")):
        assert transport.seen == [
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Why is the sky blue?"},
                ],
                "temperature": 0.2,
            }
        ]


def test_a_failing_model_is_reported_and_the_others_still_answer():
    clients = {
        "good": client(fake_transport("fine")),
        "down": client(failing(LLMError("HTTP 429: rate limited"))),
        "offline": client(failing(ConnectionResetError("reset by peer"))),
        "odd": client(lambda url, headers, payload: {"unexpected": True}),
    }
    by_label = {r.label: r for r in run_arena("hi", clients)}
    assert by_label["good"].ok and by_label["good"].answer == "fine"
    assert not by_label["down"].ok and "429" in by_label["down"].error
    assert "reset by peer" in by_label["offline"].error
    assert "unexpected response shape" in by_label["odd"].error
    assert by_label["down"].answer == ""


def test_null_content_becomes_an_empty_answer():
    def null_reply(url, headers, payload):
        return {"choices": [{"message": {"role": "assistant", "content": None}}]}

    (result,) = run_arena("hi", {"x": client(null_reply)})
    assert result.ok and result.answer == ""


def test_programming_errors_are_not_swallowed():
    with pytest.raises(KeyError):
        run_arena("hi", {"x": client(failing(KeyError("bug")))}, parallel=False)


def test_no_models_is_an_error():
    with pytest.raises(ValueError, match="no models"):
        run_arena("hi", {})


def test_seconds_come_from_the_clock_for_each_call():
    ticks = iter([10.0, 11.5, 20.0, 22.25])  # start/end of the first call, then of the second
    clients = {"a": client(fake_transport("x")), "b": client(fake_transport("y"))}
    results = run_arena("hi", clients, parallel=False, clock=lambda: next(ticks))
    assert [r.seconds for r in results] == [1.5, 2.25]


def test_a_failed_call_still_reports_how_long_it_took():
    ticks = iter([5.0, 8.0])
    (result,) = run_arena("hi", {"x": client(failing(LLMError("boom")))}, parallel=False, clock=lambda: next(ticks))
    assert result.seconds == 3.0 and not result.ok


def test_models_are_asked_at_the_same_time_when_parallel():
    barrier = threading.Barrier(2, timeout=5)  # both calls must be in flight together to get through

    def meet(reply):
        def transport(url, headers, payload):
            barrier.wait()
            return {"choices": [{"message": {"content": reply}}]}

        return transport

    results = run_arena("hi", {"a": client(meet("A")), "b": client(meet("B"))})
    assert [r.answer for r in results] == ["A", "B"]


def test_results_follow_the_input_order_even_if_a_later_model_finishes_first():
    second_done = threading.Event()

    def slow_first(url, headers, payload):
        assert second_done.wait(5)
        return {"choices": [{"message": {"content": "first"}}]}

    def quick_second(url, headers, payload):
        second_done.set()
        return {"choices": [{"message": {"content": "second"}}]}

    results = run_arena("hi", {"one": client(slow_first), "two": client(quick_second)})
    assert [r.label for r in results] == ["one", "two"]


def test_fastest_ignores_failures():
    results = [Result("a", "m", "x", 2.0), Result("b", "m", "", 0.1, "boom"), Result("c", "m", "y", 1.0)]
    assert fastest(results).label == "c"
    assert fastest([Result("b", "m", "", 0.1, "boom")]) is None
    assert fastest([]) is None


# --------------------------------------------------------------- format_table


def test_table_has_aligned_columns_and_names_the_fastest_model():
    results = [
        Result("ollama:llama3.2", "llama3.2", "Rayleigh scattering.", 3.456),
        Result("openai", "gpt", "Blue light scatters more than red light does in air.", 0.5),
    ]
    lines = format_table(results).splitlines()
    assert lines[0].split() == ["Model", "Seconds", "Tokens~", "Answer"]
    assert set(lines[1]) <= {"-", " "}
    assert lines[2].startswith("ollama:llama3.2")
    assert "3.46" in lines[2] and "0.50" in lines[3]
    assert lines[2].index("Rayleigh") == lines[3].index("Blue light")  # the answer column lines up
    assert lines[2].index("3.46") + 4 == lines[3].index("0.50") + 4  # seconds are right-aligned
    assert lines[-1] == "fastest: openai (0.50s)"
    assert all(line == line.rstrip() for line in lines)


def test_table_shortens_long_answers_and_flattens_newlines():
    long = Result("a", "m", "line one\n\nline   two " + "word " * 40, 1.0)
    row = format_table([long], max_answer=30).splitlines()[2]
    assert row.endswith("  line one line two word word...")
    assert len(row.split("  ")[-1]) == 30  # exactly max_answer characters, ellipsis included
    assert "\n" not in row


def test_table_shows_errors_and_omits_fastest_when_all_fail():
    table = format_table([Result("a", "m", "", 0.2, "HTTP 500")])
    assert "ERROR: HTTP 500" in table
    assert "fastest" not in table
    assert table.splitlines()[2].split()[2] == "-"  # no token count for a failed call


# ------------------------------------------------------------ clients_from_specs


def test_specs_pick_provider_and_model():
    clients = clients_from_specs(["ollama", "ollama:llama3.2:1b"])
    assert list(clients) == ["ollama", "ollama:llama3.2:1b"]
    assert clients["ollama"].model == "llama3.2"
    assert clients["ollama:llama3.2:1b"].model == "llama3.2:1b"  # only the first colon splits


def test_specs_accept_transports_and_report_bad_input(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        clients_from_specs(["openrouter:some/model"])
    clients = clients_from_specs(["openrouter:some/model"], transports={"openrouter:some/model": fake_transport("hi")})
    assert clients["openrouter:some/model"].ask("x") == "hi"
    with pytest.raises(LLMError, match="unknown provider"):
        clients_from_specs(["nope:model"])
    with pytest.raises(ValueError, match="duplicate"):
        clients_from_specs(["ollama", "ollama"])


# ------------------------------------------------------------------- converse


def test_perspective_flips_roles_for_each_side():
    history = [Turn("A", "hello"), Turn("B", "hi"), Turn("A", "how are you")]
    assert perspective(history, "A", "be rude") == [
        {"role": "system", "content": "be rude"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "how are you"},
    ]
    assert [m["role"] for m in perspective(history, "B")] == ["user", "assistant", "user"]


def test_two_models_talk_and_each_sees_the_other_as_the_user():
    ta, tb = scripted(["a2", "a4"]), scripted(["b1", "b3"])
    a = Speaker("A", client(ta, "ma"), system="You argue.")
    b = Speaker("B", client(tb, "mb"), system="You agree.")
    turns = list(converse(a, b, "opening", turns=4, temperature=0))
    assert [(t.speaker, t.text) for t in turns] == [("A", "opening"), ("B", "b1"), ("A", "a2"), ("B", "b3"), ("A", "a4")]
    assert len(ta.seen) == 2 and len(tb.seen) == 2  # the opening line costs no model call
    assert tb.seen[0]["messages"] == [
        {"role": "system", "content": "You agree."},
        {"role": "user", "content": "opening"},
    ]
    assert ta.seen[0]["messages"] == [
        {"role": "system", "content": "You argue."},
        {"role": "assistant", "content": "opening"},
        {"role": "user", "content": "b1"},
    ]
    assert [m["content"] for m in tb.seen[1]["messages"][1:]] == ["opening", "b1", "a2"]
    assert all(p["temperature"] == 0 for p in ta.seen + tb.seen)


def test_the_conversation_is_lazy_and_can_stop_early():
    ta, tb = scripted(["a"] * 5), scripted(["b"] * 5)
    stream = converse(Speaker("A", client(ta)), Speaker("B", client(tb)), "go", turns=6)
    assert (len(ta.seen), len(tb.seen)) == (0, 0)  # nothing runs until someone asks
    next(stream), next(stream)  # the opening, then B's first reply
    assert (len(ta.seen), len(tb.seen)) == (0, 1)


def test_converse_validates_labels_and_propagates_model_errors():
    a = Speaker("same", client(fake_transport("x")))
    with pytest.raises(ValueError, match="different labels"):
        list(converse(a, Speaker("same", client(fake_transport("y"))), "hi"))
    broken = Speaker("B", client(failing(LLMError("HTTP 500"))))
    stream = converse(Speaker("A", client(fake_transport("x"))), broken, "hi")
    assert next(stream).text == "hi"
    with pytest.raises(LLMError, match="500"):
        next(stream)


def test_replies_are_stripped_and_zero_turns_gives_only_the_opening():
    (only,) = converse(Speaker("A", client(fake_transport("x"))), Speaker("B", client(fake_transport("y"))), "hi", turns=0)
    assert only == Turn("A", "hi")
    turns = list(converse(Speaker("A", client(fake_transport("x"))), Speaker("B", client(fake_transport("  padded \n"))), "hi", turns=1))
    assert turns[1].text == "padded"
    assert format_transcript(turns) == "A: hi\n\nB: padded"


def test_names_are_exported_from_the_package():
    import genai30.llm as llm

    for name in ("run_arena", "format_table", "converse", "Speaker", "clients_from_specs", "fastest", "perspective"):
        assert getattr(llm, name) is getattr(arena, name)
