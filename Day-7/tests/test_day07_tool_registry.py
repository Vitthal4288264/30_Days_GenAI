import json
from datetime import date
from typing import Literal, Optional

import pytest

from genai30.llm.client import ChatClient, LLMError, fake_transport
from genai30.tools import (
    ToolRegistry,
    check_value,
    fake_tool_transport,
    function_schema,
    parse_docstring,
    request_message,
    run_tools,
    tool_call,
    type_schema,
)


def add(a: int, b: int = 1) -> int:
    """Add two whole numbers.

    Args:
        a: The first number.
        b (int, optional): The second number,
            one when left out.

    Returns:
        The sum.
    """
    return a + b


def shout(text: str, mark: Literal["!", "?"] = "!") -> str:
    """Upper-case a text."""
    return text.upper() + mark


def client_for(transport):
    return ChatClient("ollama", model="test-model", transport=transport)


def question(text="What is 2 + 3?"):
    return [{"role": "user", "content": text}]


# --- schemas ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (str, {"type": "string"}),
        (int, {"type": "integer"}),
        (float, {"type": "number"}),
        (bool, {"type": "boolean"}),
        (list, {"type": "array"}),
        (dict[str, int], {"type": "object"}),
        (list[list[int]], {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}),
        (Literal["a", "b"], {"type": "string", "enum": ["a", "b"]}),
        (Literal[1, 2], {"type": "integer", "enum": [1, 2]}),
        (Optional[int], {"type": "integer"}),
        (str | None, {"type": "string"}),
    ],
)
def test_type_schema(annotation, expected):
    assert type_schema(annotation) == expected


@pytest.mark.parametrize("annotation", [bytes, date, int | str, Literal["a", 1], set[int]])
def test_unsupported_types_are_rejected(annotation):
    with pytest.raises(TypeError, match="unsupported"):
        type_schema(annotation)


def test_function_schema_uses_signature_and_docstring():
    assert function_schema(add) == {
        "name": "add",
        "description": "Add two whole numbers.",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "integer", "description": "The first number."},
                "b": {"type": "integer", "description": "The second number, one when left out."},
            },
            "required": ["a"],
            "additionalProperties": False,
        },
    }


def test_name_and_description_can_be_overridden():
    spec = function_schema(add, name="sum_two", description="Sum.")
    assert (spec["name"], spec["description"]) == ("sum_two", "Sum.")


def test_docstring_summary_is_the_first_paragraph():
    assert parse_docstring("One line\n    still the summary.\n\n    Longer notes.") == ("One line still the summary.", {})
    assert parse_docstring(None) == ("", {})


def test_string_annotations_are_resolved():
    def later(count: "int") -> None:
        pass

    assert function_schema(later)["parameters"]["properties"]["count"] == {"type": "integer"}


def test_untyped_and_unnameable_parameters_are_rejected():
    def untyped(x):
        pass

    def starred(*values: int):
        pass

    with pytest.raises(TypeError, match="annotation"):
        function_schema(untyped)
    with pytest.raises(TypeError, match="by name"):
        function_schema(starred)


def test_lambda_name_is_rejected():
    with pytest.raises(ValueError, match="invalid tool name"):
        function_schema(lambda: None)


def test_check_value_points_at_the_bad_item():
    with pytest.raises(ValueError, match=r"nums\[1\]"):
        check_value([1, "2"], type_schema(list[int]), "nums")


# --- registry --------------------------------------------------------------------------------------------------


def test_register_both_decorator_forms_return_the_function():
    registry = ToolRegistry()

    @registry.register
    def one() -> int:
        return 1

    @registry.register(name="second", description="Two.")
    def two() -> int:
        return 2

    assert (one(), two()) == (1, 2)
    assert [s["function"]["name"] for s in registry.schemas()] == ["one", "second"]
    assert all(s["type"] == "function" for s in registry.schemas())


def test_duplicate_names_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry(add, add)


@pytest.mark.parametrize("arguments", ['{"a": 2, "b": 3}', {"a": 2, "b": 3}])
def test_execute_accepts_a_json_string_or_an_object(arguments):
    assert ToolRegistry(add).execute("add", arguments) == (True, "5")


@pytest.mark.parametrize("arguments", ['{"a": 4}', '{"a": 4, "b": null}'])
def test_missing_or_null_optional_argument_uses_the_default(arguments):
    assert ToolRegistry(add).execute("add", arguments) == (True, "5")


def test_text_results_pass_through_and_other_results_become_json():
    def info() -> dict:
        return {"day": date(2026, 1, 2), "tags": ["a"]}

    registry = ToolRegistry(shout, info)
    assert registry.execute("shout", '{"text": "hi"}') == (True, "HI!")
    assert json.loads(registry.execute("info", "")[1]) == {"day": "2026-01-02", "tags": ["a"]}


@pytest.mark.parametrize(
    ("name", "arguments", "fragment"),
    [
        ("nope", "{}", "unknown tool 'nope'"),
        ("add", "{broken", "bad arguments"),
        ("add", "[1, 2]", "must be a JSON object"),
        ("add", "{}", "missing arguments ['a']"),
        ("add", '{"a": 1, "c": 2}', "unknown arguments ['c']"),
        ("add", '{"a": "1"}', "a must be of type integer"),
        ("add", '{"a": true}', "a must be of type integer"),
        ("add", '{"a": 1.5}', "a must be of type integer"),
        ("add", '{"a": null}', "a must not be null"),
        ("shout", '{"text": "hi", "mark": "."}', "mark must be one of"),
    ],
)
def test_bad_requests_become_error_text(name, arguments, fragment):
    ok, result = ToolRegistry(add, shout).execute(name, arguments)
    assert not ok
    assert fragment in json.loads(result)["error"]


def test_a_rejected_request_never_calls_the_function():
    seen = []

    def record(n: int) -> None:
        seen.append(n)

    ToolRegistry(record).execute("record", '{"n": "x"}')
    assert seen == []


def test_a_raising_tool_becomes_error_text():
    def divide(a: float, b: float) -> float:
        return a / b

    ok, result = ToolRegistry(divide).execute("divide", '{"a": 1, "b": 0}')
    assert not ok and "ZeroDivisionError" in result


# --- the loop --------------------------------------------------------------------------------------------------


def test_plain_answer_needs_one_request():
    transport = fake_tool_transport("Five.")
    run = run_tools(client_for(transport), question(), ToolRegistry(add))
    assert (run.answer, run.rounds, run.calls) == ("Five.", 1, [])
    assert transport.seen[0]["tools"] == ToolRegistry(add).schemas()


def test_several_calls_in_one_reply_are_all_answered_in_order():
    calls = [tool_call("add", {"a": 2, "b": 3}, "c1"), tool_call("shout", {"text": "ok"}, "c2")]
    transport = fake_tool_transport(calls, "Done.")
    run = run_tools(client_for(transport), question(), ToolRegistry(add, shout))
    assert run.answer == "Done." and run.rounds == 2
    assert [(c.name, c.result, c.ok) for c in run.calls] == [("add", "5", True), ("shout", "OK!", True)]
    sent = transport.seen[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "tool"]
    assert sent[1]["tool_calls"] == calls
    assert [(m["tool_call_id"], m["content"]) for m in sent[2:]] == [("c1", "5"), ("c2", "OK!")]
    assert run.messages == sent + [{"role": "assistant", "content": "Done."}]


def test_the_model_can_chain_calls_over_several_rounds():
    transport = fake_tool_transport([tool_call("add", {"a": 1}, "c1")], [tool_call("add", {"a": 2, "b": 2}, "c2")], "4")
    run = run_tools(client_for(transport), question(), ToolRegistry(add))
    assert run.rounds == 3 and [c.result for c in run.calls] == ["2", "4"]


def test_an_error_is_sent_back_so_the_model_can_retry():
    transport = fake_tool_transport([tool_call("add", {"a": "two"}, "c1")], [tool_call("add", {"a": 2}, "c2")], "3")
    run = run_tools(client_for(transport), question(), ToolRegistry(add))
    assert [c.ok for c in run.calls] == [False, True]
    assert "error" in transport.seen[1]["messages"][-1]["content"]


def test_the_loop_stops_without_running_tools_it_cannot_report():
    ran = []

    def again() -> str:
        ran.append(1)
        return "more"

    transport = fake_tool_transport(*[[tool_call("again", {}, f"c{i}")] for i in range(5)])
    with pytest.raises(LLMError, match="after 3 requests"):
        run_tools(client_for(transport), question(), ToolRegistry(again), max_rounds=3)
    assert len(transport.seen) == 3 and len(ran) == 2


def test_max_rounds_must_be_positive():
    with pytest.raises(ValueError):
        run_tools(client_for(fake_tool_transport()), question(), ToolRegistry(), max_rounds=0)


def test_input_messages_are_not_mutated_and_options_are_forwarded():
    messages = question()
    transport = fake_tool_transport([tool_call("add", {"a": 1}, "c1")], "2")
    run_tools(client_for(transport), messages, ToolRegistry(add), temperature=0)
    assert messages == question()
    assert [p["temperature"] for p in transport.seen] == [0, 0]
    assert len(transport.seen[0]["messages"]) == 1  # the first payload is not changed by later rounds


def test_an_empty_registry_sends_no_tools_key():
    transport = fake_tool_transport("hi")
    run_tools(client_for(transport), question(), ToolRegistry())
    assert "tools" not in transport.seen[0]


def test_a_malformed_call_raises_before_any_tool_runs():
    ran = []

    def mark() -> None:
        ran.append(1)

    transport = fake_tool_transport([tool_call("mark", {}, "c1"), {"function": {"name": "mark"}}])
    with pytest.raises(LLMError, match="malformed"):
        run_tools(client_for(transport), question(), ToolRegistry(mark))
    assert ran == []


def test_request_message_sends_the_key_and_model():
    seen = {}

    def transport(url, headers, payload):
        seen.update(url=url, headers=headers, payload=payload)
        return fake_transport("yes")(url, headers, payload)

    client = ChatClient("openai", model="test-model", api_key="k", transport=transport)
    assert request_message(client, question())["content"] == "yes"
    assert seen["url"].endswith("/chat/completions")
    assert seen["headers"]["Authorization"] == "Bearer k"
    assert seen["payload"]["model"] == "test-model"


@pytest.mark.parametrize("body", [{}, {"choices": []}, {"choices": [{"message": "text"}]}, None])
def test_unexpected_response_shapes_raise(body):
    with pytest.raises(LLMError, match="unexpected response"):
        request_message(client_for(lambda *_: body), question())


def test_fake_transport_reports_when_it_runs_out():
    with pytest.raises(LLMError, match="no replies left"):
        run_tools(client_for(fake_tool_transport()), question(), ToolRegistry(add))
