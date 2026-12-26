import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pydantic")

from pydantic import BaseModel, ValidationError, model_validator  # noqa: E402

import genai30  # noqa: E402
from genai30.deals.__main__ import main  # noqa: E402
from genai30.deals.scanner import Listing, load_feed, render_feed, scan_deals  # noqa: E402
from genai30.deals.schema import Deal, DealSelection, parse_price  # noqa: E402
from genai30.deals.structured import (  # noqa: E402
    Attempt, ScriptedTransport, StructuredOutputError, ask_structured, extract_json, format_errors, system_prompt)
from genai30.llm import ChatClient, LLMError  # noqa: E402

URL = "https://deals.example.com/p/{}"


def deal(n=1, **over):
    item = {"title": f"Product {n}", "summary": f"A fair price for product {n}.", "price": 19.99, "url": URL.format(n)}
    return {**item, **over}


def reply(*deals, **top):
    return json.dumps({"deals": list(deals), **top})


FEED = [Listing(f"Product {n}", f"Product {n} for ${n * 10}.00, was ${n * 20}.00.", URL.format(n)) for n in range(1, 5)]


def client_for(*replies):
    transport = ScriptedTransport(list(replies))
    return ChatClient("ollama", model="test-model", transport=transport), transport


# ---- prices -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("$1,299.00", 1299.0), ("49.99", 49.99), (" $ 5 ", 5.0), ("USD 12", 12.0), ("12 usd", 12.0), ("US$7.5", 7.5),
    ("1,000", 1000.0), ("0.99", 0.99), ("$12,345,678.90", 12345678.9), (19, 19.0), (19.5, 19.5)])
def test_price_accepts_what_models_write(text, expected):
    assert Deal(**deal(price=text)).price == expected


@pytest.mark.parametrize("text", [
    "free", "from $10 to $20", "$-5", "", "$", "1,29", "1,2345", "12.50.1", "NaN", "Infinity", "10 dollars",
    "about 50", "€20", "$10 $20"])
def test_price_rejects_text_that_is_not_one_number(text):
    with pytest.raises(ValidationError, match="single number"):
        Deal(**deal(price=text))


@pytest.mark.parametrize("value", [True, False, None, [], {}, 0, 0.0, -3, "0", "$0.00", float("inf"), float("nan")])
def test_price_rejects_other_values(value):
    with pytest.raises(ValidationError):
        Deal(**deal(price=value))


def test_price_infinity_in_json_is_rejected():
    text = '{"title": "Product 1", "summary": "A fair price for it.", "price": Infinity, "url": "https://a.example/1"}'
    with pytest.raises(ValidationError):
        Deal.model_validate_json(text)


def test_parse_price_leaves_other_types_for_pydantic():
    assert parse_price(12) == 12 and parse_price(None) is None
    with pytest.raises(ValueError, match="not true or false"):
        parse_price(True)


# ---- Deal -------------------------------------------------------------------------------------------------------

def test_deal_strips_whitespace_and_converts_the_price():
    parsed = Deal.model_validate(deal(title="  Padded title ", price="$1,299.50"))
    assert (parsed.title, parsed.price) == ("Padded title", 1299.5)


def test_deal_rejects_unknown_keys_and_missing_keys():
    with pytest.raises(ValidationError, match="Extra inputs"):
        Deal.model_validate(deal(rating=5))
    item = deal()
    del item["url"]
    with pytest.raises(ValidationError, match="Field required"):
        Deal.model_validate(item)


@pytest.mark.parametrize("field, value", [("title", "ab"), ("title", "x" * 121), ("summary", "too short"),
                                          ("summary", "x" * 401)])
def test_deal_text_length_limits(field, value):
    with pytest.raises(ValidationError):
        Deal.model_validate(deal(**{field: value}))


@pytest.mark.parametrize("url", ["ftp://deals.example.com/p/1", "https://", "deals.example.com/p/1", "", "javascript:alert(1)"])
def test_deal_url_must_be_a_full_http_link(url):
    with pytest.raises(ValidationError, match="full http"):
        Deal.model_validate(deal(url=url))


def test_deal_url_check_against_the_feed_only_runs_with_a_context():
    Deal.model_validate(deal(url="https://anywhere.example/x"))
    Deal.model_validate(deal(url="https://anywhere.example/x"), context={})
    Deal.model_validate(deal(url="https://anywhere.example/x"), context={"limit": 3})
    Deal.model_validate(deal(), context={"urls": {URL.format(1)}})
    with pytest.raises(ValidationError, match="not in the feed"):
        Deal.model_validate(deal(), context={"urls": {URL.format(2)}})
    with pytest.raises(ValidationError, match="not in the feed"):
        Deal.model_validate(deal(), context={"urls": set()})


def test_json_schema_is_what_the_model_is_shown():
    schema = DealSelection.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["deals"]
    inner = schema["$defs"]["Deal"]
    assert inner["additionalProperties"] is False
    assert inner["required"] == ["title", "summary", "price", "url"]
    assert inner["properties"]["price"]["exclusiveMinimum"] == 0
    assert "copied exactly" in inner["properties"]["url"]["description"]


# ---- DealSelection ----------------------------------------------------------------------------------------------

def test_selection_accepts_a_list_of_deals():
    parsed = DealSelection.model_validate_json(reply(deal(1), deal(2)))
    assert [d.url for d in parsed.deals] == [URL.format(1), URL.format(2)]


def test_selection_needs_between_one_and_ten_deals():
    with pytest.raises(ValidationError, match="at least 1"):
        DealSelection.model_validate_json(reply())
    DealSelection.model_validate_json(reply(*[deal(n) for n in range(1, 11)]))
    with pytest.raises(ValidationError, match="at most 10"):
        DealSelection.model_validate_json(reply(*[deal(n) for n in range(1, 12)]))


def test_selection_rejects_the_same_listing_twice():
    with pytest.raises(ValidationError, match="repeated: https://deals.example.com/p/1"):
        DealSelection.model_validate_json(reply(deal(1), deal(2), deal(1, title="Same link again")))


def test_selection_limit_comes_from_the_context():
    three = reply(deal(1), deal(2), deal(3))
    assert len(DealSelection.model_validate_json(three).deals) == 3
    assert len(DealSelection.model_validate_json(three, context={"limit": 3}).deals) == 3
    with pytest.raises(ValidationError, match="at most 2 deals, got 3"):
        DealSelection.model_validate_json(three, context={"limit": 2})


def test_selection_rejects_unknown_top_level_keys():
    with pytest.raises(ValidationError, match="Extra inputs"):
        DealSelection.model_validate_json(reply(deal(1), note="here you go"))


def test_selection_error_points_at_the_nested_field():
    with pytest.raises(ValidationError) as caught:
        DealSelection.model_validate_json(reply(deal(1), deal(2, price="free")))
    assert caught.value.errors()[0]["loc"] == ("deals", 1, "price")


# ---- extract_json -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ('{"a": 1}', '{"a": 1}'),
    ('  \n{"a": 1}\n ', '{"a": 1}'),
    ('```json\n{"a": 1}\n```', '{"a": 1}'),
    ('```\n{"a": 1}\n```', '{"a": 1}'),
    ('Sure! Here you go: {"a": 1} Hope that helps.', '{"a": 1}'),
    ('Pick {these} then:\n{"a": 1}', '{"a": 1}'),
    ('{"a": {"b": "}"}, "c": ["]"]} and a stray }', '{"a": {"b": "}"}, "c": ["]"]}'),
    ('{"a": 1} {"b": 2}', '{"a": 1}'),
    ('[1, 2, 3]', '[1, 2, 3]'),
    ('Here: [1, 2] done', '[1, 2]'),
    ('```json\n[{"a": 1}]\n```', '[{"a": 1}]'),
    ('{"text": "a \\"quoted\\" brace {"}', '{"text": "a \\"quoted\\" brace {"}'),
])
def test_extract_json_finds_the_first_json_value(text, expected):
    assert extract_json(text) == expected


@pytest.mark.parametrize("text", ["no json here", "", '{"a": 1,}', '{"a": ', "[1, 2"])
def test_extract_json_returns_the_text_when_there_is_nothing_to_find(text):
    assert extract_json(text) == text


# ---- format_errors ----------------------------------------------------------------------------------------------

def problems(text, model=DealSelection, context=None):
    with pytest.raises(ValidationError) as caught:
        model.model_validate_json(text, context=context)
    return format_errors(caught.value)


def test_errors_have_one_line_with_the_path_and_the_value():
    out = problems(reply(deal(1), deal(2, price="free")))
    assert out == '- deals.1.price: price must be a single number such as 49.99 (you sent "free")'


def test_errors_drop_the_value_error_prefix_and_keep_every_problem():
    out = problems(reply(deal(1, title="x", url="ftp://x")))
    assert "Value error" not in out
    assert out.splitlines() == ['- deals.0.title: String should have at least 3 characters (you sent "x")',
                                '- deals.0.url: url must be a full http(s) link (you sent "ftp://x")']


def test_errors_for_text_that_is_not_json_name_the_whole_reply():
    out = problems('{"deals": [')
    assert out.startswith("- (whole reply): not valid JSON (") and "EOF" in out


def test_a_rule_about_the_whole_reply_does_not_repeat_the_reply():
    class Ordered(BaseModel):
        a: int
        b: int

        @model_validator(mode="after")
        def _order(self):
            if self.a >= self.b:
                raise ValueError("a must be smaller than b")
            return self

    assert problems('{"a": 5, "b": 1}', Ordered) == "- (whole reply): a must be smaller than b"


def test_errors_shorten_long_values():
    out = problems(reply(deal(1, summary="x" * 500)))
    assert "..." in out and len(out) < 200


def test_errors_stop_after_eight_lines():
    out = problems(reply(*[deal(n, title="x", summary="y") for n in range(1, 6)]))
    lines = out.splitlines()
    assert len(lines) == 9 and lines[-1] == "- ... and 2 more"


def test_errors_work_for_a_model_that_is_not_a_deal():
    class Point(BaseModel):
        x: int

    assert problems('{"x": "left"}', Point).startswith("- x: Input should be a valid integer")


# ---- ask_structured ---------------------------------------------------------------------------------------------

def test_a_valid_first_reply_costs_one_call():
    client, transport = client_for(reply(deal(1)))
    result = ask_structured(client, DealSelection, "find deals")
    assert result.value.deals[0].title == "Product 1"
    assert result.retries == 0 and result.attempts == [Attempt(reply(deal(1)), None)]
    assert len(transport.calls) == 1


def test_the_first_call_carries_the_schema_and_the_question():
    client, transport = client_for(reply(deal(1)))
    ask_structured(client, DealSelection, "find deals", system="You are a shopper.")
    system, user = transport.calls[0]["messages"]
    assert system["role"] == "system" and system["content"].startswith("You are a shopper.\n\n")
    assert json.dumps(DealSelection.model_json_schema(), separators=(",", ":")) in system["content"]
    assert user == {"role": "user", "content": "find deals"}
    assert system_prompt(DealSelection).startswith("Reply with one JSON object")


def test_a_bad_reply_is_sent_back_with_its_problems():
    bad = reply(deal(1, price="from $10"))
    client, transport = client_for(bad, reply(deal(1, price=10)))
    result = ask_structured(client, DealSelection, "find deals")
    assert result.value.deals[0].price == 10 and result.retries == 1
    first, second = transport.calls
    assert len(first["messages"]) == 2
    assert len(second["messages"]) == 4
    assert second["messages"][2] == {"role": "assistant", "content": bad}
    feedback = second["messages"][3]
    assert feedback["role"] == "user"
    assert 'deals.0.price: price must be a single number such as 49.99 (you sent "from $10")' in feedback["content"]
    assert "corrected JSON object" in feedback["content"]
    assert [a.problems is None for a in result.attempts] == [False, True]


def test_each_retry_adds_to_the_conversation():
    client, transport = client_for("not json", reply(), reply(deal(1)))
    result = ask_structured(client, DealSelection, "find deals", retries=2)
    assert result.retries == 2
    assert [len(c["messages"]) for c in transport.calls] == [2, 4, 6]
    assert "not valid JSON" in transport.calls[1]["messages"][3]["content"]
    assert "at least 1" in transport.calls[2]["messages"][5]["content"]


def test_giving_up_raises_with_every_attempt():
    client, transport = client_for("one", "two", "three", "four")
    with pytest.raises(StructuredOutputError, match=r"no valid DealSelection after 3 attempt\(s\)") as caught:
        ask_structured(client, DealSelection, "find deals", retries=2)
    assert len(transport.calls) == 3
    assert [a.reply for a in caught.value.attempts] == ["one", "two", "three"]
    assert all(a.problems for a in caught.value.attempts)
    assert "not valid JSON" in str(caught.value)


def test_no_retries_means_one_call():
    client, transport = client_for("nope", reply(deal(1)))
    with pytest.raises(StructuredOutputError):
        ask_structured(client, DealSelection, "x", retries=0)
    assert len(transport.calls) == 1


def test_a_negative_retry_count_is_the_same_as_none():
    client, transport = client_for("nope", reply(deal(1)))
    with pytest.raises(StructuredOutputError):
        ask_structured(client, DealSelection, "x", retries=-4)
    assert len(transport.calls) == 1


def test_a_failed_call_is_not_a_bad_answer_and_is_not_retried():
    client, transport = client_for()
    with pytest.raises(LLMError, match="no replies left"):
        ask_structured(client, DealSelection, "x")
    assert len(transport.calls) == 1
    client, transport = client_for("nope")
    with pytest.raises(LLMError, match="no replies left"):
        ask_structured(client, DealSelection, "x", retries=2)
    assert len(transport.calls) == 2


def test_options_reach_every_call():
    client, transport = client_for("nope", reply(deal(1)))
    ask_structured(client, DealSelection, "x", temperature=0, max_tokens=300)
    assert [(c["temperature"], c["max_tokens"]) for c in transport.calls] == [(0, 300), (0, 300)]


def test_the_context_reaches_the_validators():
    client, _ = client_for(reply(deal(9)), reply(deal(1)))
    result = ask_structured(client, DealSelection, "x", context={"urls": {URL.format(1)}})
    assert result.retries == 1 and result.attempts[0].problems.startswith("- deals.0.url: url is not in the feed")


def test_a_reply_wrapped_in_prose_and_a_code_fence_is_accepted():
    client, transport = client_for(f"Here are the deals:\n```json\n{reply(deal(1))}\n```\nEnjoy!")
    assert ask_structured(client, DealSelection, "x").retries == 0 and len(transport.calls) == 1


def test_it_works_with_any_pydantic_model():
    class Point(BaseModel):
        x: int
        y: int

    client, _ = client_for('{"x": 1}', '{"x": 1, "y": 2}')
    result = ask_structured(client, Point, "where?")
    assert result.value == Point(x=1, y=2) and "y: Field required" in result.attempts[0].problems


def test_the_scripted_transport_returns_replies_in_order_and_copies_requests():
    transport = ScriptedTransport(["a", "b"])
    payload = {"messages": [{"role": "user", "content": "hi"}]}
    first = transport("http://x", {}, payload)
    payload["messages"].append({"role": "user", "content": "later"})
    assert first["choices"][0]["message"]["content"] == "a"
    assert transport("http://x", {}, payload)["choices"][0]["message"]["content"] == "b"
    assert len(transport.calls[0]["messages"]) == 1 and len(transport.calls[1]["messages"]) == 2
    with pytest.raises(LLMError):
        transport("http://x", {}, payload)


# ---- the scanner ------------------------------------------------------------------------------------------------

def test_the_feed_is_shown_to_the_model_with_its_links():
    text = render_feed(FEED[:2])
    assert text == ("1. Product 1\nProduct 1 for $10.00, was $20.00.\nurl: https://deals.example.com/p/1\n\n"
                    "2. Product 2\nProduct 2 for $20.00, was $40.00.\nurl: https://deals.example.com/p/2")
    client, transport = client_for(reply(deal(1)))
    scan_deals(client, FEED, limit=2)
    user = transport.calls[0]["messages"][1]["content"]
    assert user.startswith("Pick the 2 best deals") and all(item.url in user for item in FEED)
    assert "copy each url exactly" in transport.calls[0]["messages"][0]["content"]


def test_scan_returns_validated_deals():
    client, _ = client_for(reply(deal(2, price="$20.00"), deal(1, price=10)))
    result = scan_deals(client, FEED, limit=3)
    assert [(d.url, d.price) for d in result.value.deals] == [(URL.format(2), 20.0), (URL.format(1), 10.0)]


def test_a_made_up_link_is_sent_back_and_fixed():
    client, transport = client_for(reply(deal(7)), reply(deal(3)))
    result = scan_deals(client, FEED)
    assert result.value.deals[0].url == URL.format(3)
    assert "deals.0.url: url is not in the feed" in transport.calls[1]["messages"][3]["content"]


def test_more_deals_than_asked_for_is_sent_back():
    client, transport = client_for(reply(deal(1), deal(2), deal(3)), reply(deal(1), deal(2)))
    result = scan_deals(client, FEED, limit=2)
    assert len(result.value.deals) == 2
    assert "asked for at most 2 deals, got 3" in transport.calls[1]["messages"][3]["content"]


def test_scan_gives_up_after_the_retries():
    client, transport = client_for(reply(deal(7)), reply(deal(8)), reply(deal(9)), reply(deal(1)))
    with pytest.raises(StructuredOutputError):
        scan_deals(client, FEED, retries=2)
    assert len(transport.calls) == 3


def test_scan_checks_its_arguments_before_calling_the_model():
    client, transport = client_for(reply(deal(1)))
    with pytest.raises(ValueError, match="empty"):
        scan_deals(client, [])
    with pytest.raises(ValueError, match="at least 1"):
        scan_deals(client, FEED, limit=0)
    assert transport.calls == []


def test_load_feed_reads_listings(tmp_path):
    path = tmp_path / "feed.json"
    path.write_text(json.dumps([{"title": "A", "description": "B", "url": "https://x.example/1", "extra": 1}]))
    assert load_feed(path) == [Listing("A", "B", "https://x.example/1")]


@pytest.mark.parametrize("data, message", [
    ({"title": "A"}, "JSON list"),
    (["text"], "listing 1 needs"),
    ([{"title": "A", "description": "B"}], "listing 1 needs"),
    ([{"title": "A", "description": "", "url": "u"}], "listing 1 needs"),
    ([{"title": "A", "description": "B", "url": 5}], "listing 1 needs"),
])
def test_load_feed_names_the_bad_listing(tmp_path, data, message):
    path = tmp_path / "feed.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        load_feed(path)


def test_load_feed_rejects_text_that_is_not_json(tmp_path):
    path = tmp_path / "feed.json"
    path.write_text("not json")
    with pytest.raises(ValueError):
        load_feed(path)


# ---- the command line -------------------------------------------------------------------------------------------

@pytest.fixture
def feed_file(tmp_path):
    path = tmp_path / "feed.json"
    path.write_text(json.dumps([{"title": i.title, "description": i.description, "url": i.url} for i in FEED]))
    return str(path)


def test_cli_prints_the_deals(feed_file, capsys):
    transport = ScriptedTransport([reply(deal(1, price="$1,299.5", summary="Half off the usual price."))])
    assert main([feed_file, "--model", "m", "--limit", "2"], transport=transport) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "1 deal(s), 0 retries"
    assert "$  1,299.50  Product 1" in out and "Half off the usual price." in out and URL.format(1) in out
    assert transport.calls[0]["model"] == "m" and "Pick the 2 best" in transport.calls[0]["messages"][1]["content"]


def test_cli_counts_retries(feed_file, capsys):
    transport = ScriptedTransport(["oops", reply(deal(1))])
    assert main([feed_file, "--model", "m"], transport=transport) == 0
    assert capsys.readouterr().out.splitlines()[0] == "1 deal(s), 1 retry"


def test_cli_reports_a_model_that_never_gets_it_right(feed_file, capsys):
    transport = ScriptedTransport(["oops"] * 5)
    assert main([feed_file, "--model", "m", "--retries", "1"], transport=transport) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "no valid DealSelection after 2 attempt(s)" in captured.err
    assert len(transport.calls) == 2


@pytest.mark.parametrize("what", ["missing file", "empty feed", "no model"])
def test_cli_reports_setup_problems(tmp_path, feed_file, capsys, monkeypatch, what):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    args = {"missing file": [str(tmp_path / "nope.json"), "--model", "m"],
            "empty feed": [str(tmp_path / "empty.json"), "--model", "m"],
            "no model": [feed_file, "--provider", "openai"]}[what]
    (tmp_path / "empty.json").write_text("[]")
    assert main(args, transport=ScriptedTransport([reply(deal(1))])) == 1
    assert capsys.readouterr().err.startswith("failed: ")


def test_cli_rejects_an_unknown_provider(feed_file):
    with pytest.raises(SystemExit) as caught:
        main([feed_file, "--provider", "nowhere"])
    assert caught.value.code == 2


def test_the_module_runs_and_importing_the_package_does_not_need_pydantic():
    source = str(Path(genai30.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": source}
    help_text = subprocess.run([sys.executable, "-m", "genai30.deals", "--help"], capture_output=True, text=True, env=env)
    assert help_text.returncode == 0 and "Pick the best deals" in help_text.stdout
    probe = subprocess.run([sys.executable, "-c", "import sys, genai30.deals; print('pydantic' in sys.modules)"],
                           capture_output=True, text=True, env=env)
    assert probe.stdout.strip() == "False"
