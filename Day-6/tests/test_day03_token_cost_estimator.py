import sys
import types

import pytest

import genai30.llm as llm
from genai30.llm.tokens import (
    Estimate,
    ModelSpec,
    count_messages,
    estimate_call,
    estimate_cost,
    format_estimate,
    heuristic_tokens,
    load_specs,
    tiktoken_counter,
    trim_history,
)
from genai30.web.summarizer import build_messages, html_to_page


def msg(role, content):
    return {"role": role, "content": content}


# ---- heuristic counter -----------------------------------------------------------------


def test_heuristic_matches_a_simple_sentence():
    assert heuristic_tokens("Hello, world!") == 4  # Hello , world !
    assert heuristic_tokens("") == 0
    assert heuristic_tokens("   \t ") == 0  # spaces and tabs are free


def test_heuristic_long_words_cost_more_than_short_ones():
    assert heuristic_tokens("the") == 1
    assert heuristic_tokens("internationalisation") == 4  # 20 letters at ~5 per token


def test_heuristic_groups_digits_by_three_and_counts_symbols_and_newline_runs():
    assert heuristic_tokens("1234567") == 3  # 123 456 7
    assert heuristic_tokens("a\n\n\nb") == 3  # a, one newline run, b
    assert heuristic_tokens("def f(x): return x") == 9
    assert heuristic_tokens("日本語") == 3  # non-ASCII text: one token per character


def test_heuristic_is_in_a_sane_range_for_prose():
    text = ("The quick brown fox jumps over the lazy dog while the sun sets slowly. " * 40).strip()
    words = len(text.split())
    assert words <= heuristic_tokens(text) <= 2 * words  # loose sanity bound, not a calibration


# ---- message counting ------------------------------------------------------------------


def test_count_messages_adds_framing_overhead():
    # reply priming 3 + per message 3 + len("user") + len("abcd")
    assert count_messages([msg("user", "abcd")], counter=len) == 3 + 3 + 4 + 4
    assert count_messages([], counter=len) == 3
    assert count_messages([msg("user", "x")], counter=len, per_message=0, reply_priming=0) == 5


def test_count_messages_tolerates_missing_or_none_content():
    assert count_messages([{"role": "assistant", "content": None}, {"role": "tool"}], counter=len) == 3 + (
        3 + 9
    ) + (3 + 4)


# ---- model specs and costs -------------------------------------------------------------


def test_modelspec_validates_its_numbers():
    with pytest.raises(ValueError):
        ModelSpec(context_window=0)
    with pytest.raises(ValueError):
        ModelSpec(context_window=10, input_per_mtok=-1)
    assert ModelSpec(context_window=10).output_per_mtok == 0.0  # free by default (local models)


def test_load_specs_parses_a_json_mapping():
    specs = load_specs('{"a": {"context_window": 8192, "input_per_mtok": 0.5, "output_per_mtok": 1.5}, "b": {"context_window": 4}}')
    assert specs["a"] == ModelSpec(8192, 0.5, 1.5)
    assert specs["b"].input_per_mtok == 0.0


@pytest.mark.parametrize(
    "text",
    ["[]", '{"a": 3}', '{"a": {"input_per_mtok": 1}}', '{"a": {"context_window": 10, "price": 1}}', "not json"],
)
def test_load_specs_rejects_bad_input_with_value_error(text):
    with pytest.raises(ValueError):
        load_specs(text)


def test_estimate_cost_uses_per_million_prices():
    spec = ModelSpec(context_window=1_000_000, input_per_mtok=2.0, output_per_mtok=8.0)
    est = estimate_cost(spec, input_tokens=1_000_000, output_tokens=500_000)
    assert est.input_cost == pytest.approx(2.0)
    assert est.output_cost == pytest.approx(4.0)
    assert est.total_cost == pytest.approx(6.0)
    assert est.total_tokens == 1_500_000


def test_free_models_cost_nothing_and_negative_counts_are_rejected():
    assert estimate_cost(ModelSpec(100), 50, 10).total_cost == 0
    with pytest.raises(ValueError):
        estimate_cost(ModelSpec(100), -1, 0)


def test_fits_and_headroom_at_the_boundary():
    spec = ModelSpec(context_window=100)
    exact = estimate_cost(spec, 60, 40)
    assert exact.fits and exact.headroom == 0
    over = estimate_cost(spec, 60, 41)
    assert not over.fits and over.headroom == -1


def test_estimate_call_is_input_count_plus_full_output_reserve():
    messages = [msg("system", "be brief"), msg("user", "hello there")]
    spec = ModelSpec(context_window=1000, input_per_mtok=1.0, output_per_mtok=2.0)
    est = estimate_call(messages, spec, max_output_tokens=200, counter=len)
    assert est.input_tokens == count_messages(messages, counter=len)
    assert est.output_tokens == 200
    assert est.context_window == 1000
    assert est.total_cost == pytest.approx((est.input_tokens * 1.0 + 200 * 2.0) / 1_000_000)


def test_format_estimate_reports_fit_and_overflow():
    spec = ModelSpec(context_window=100, input_per_mtok=1_000_000)
    assert format_estimate(estimate_cost(spec, 10, 5), "ok") == "ok: 10 in + 5 out = 15 of 100 tokens (fits), ~$10.0000"
    assert "OVER by 20" in format_estimate(estimate_cost(spec, 100, 20))


# ---- trimming a long conversation ------------------------------------------------------


def chat():
    return [
        msg("system", "rules"),
        msg("user", "first question " * 4),
        msg("assistant", "first answer " * 4),
        msg("user", "second question"),
        msg("assistant", "second answer"),
        msg("user", "latest"),
    ]


def test_trim_history_is_a_no_op_when_everything_fits():
    messages = chat()
    trimmed = trim_history(messages, 10_000, counter=len)
    assert trimmed == messages and trimmed is not messages


def test_trim_history_drops_the_oldest_non_system_messages_first():
    messages = chat()
    budget = count_messages(messages[3:], counter=len) + count_messages([messages[0]], counter=len, reply_priming=0)
    trimmed = trim_history(messages, budget, counter=len)
    assert trimmed == [messages[0]] + messages[3:]
    assert count_messages(trimmed, counter=len) <= budget
    assert len(messages) == 6  # the input list is not modified


def test_trim_history_budget_is_exact_to_the_token():
    messages = chat()
    exact = count_messages(messages[3:], counter=len) + count_messages([messages[0]], counter=len, reply_priming=0)
    assert trim_history(messages, exact, counter=len) == [messages[0]] + messages[3:]
    assert trim_history(messages, exact - 1, counter=len) == [messages[0]] + messages[4:]


def test_trim_history_keeps_system_messages_and_stops_at_the_first_miss():
    messages = [msg("system", "s"), msg("user", "tiny"), msg("assistant", "x" * 500), msg("user", "last")]
    trimmed = trim_history(messages, 60, counter=len)
    # the big assistant turn does not fit, so the older "tiny" turn is not kept either
    assert trimmed == [messages[0], messages[3]]


def test_trim_history_raises_when_even_the_newest_message_is_too_big():
    with pytest.raises(ValueError):
        trim_history([msg("system", "s"), msg("user", "x" * 500)], 30, counter=len)


def test_trim_history_handles_empty_and_system_only_input():
    assert trim_history([], 10, counter=len) == []
    assert trim_history([msg("system", "s")], 100, counter=len) == [msg("system", "s")]


# ---- optional tiktoken adapter (a fake module keeps it offline) -------------------------


def test_tiktoken_counter_explains_the_missing_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", None)  # makes `import tiktoken` raise ImportError
    with pytest.raises(ImportError, match=r"\.\[tokens\]"):
        tiktoken_counter()


def test_tiktoken_counter_encodes_with_special_tokens_allowed(monkeypatch):
    calls = []

    class FakeEncoding:
        def encode(self, text, **kwargs):
            calls.append((text, kwargs))
            return text.split()

    fake = types.SimpleNamespace(get_encoding=lambda name: FakeEncoding())
    monkeypatch.setitem(sys.modules, "tiktoken", fake)
    counter = tiktoken_counter("some_encoding")
    assert counter("one two three <|endoftext|>") == 4
    assert calls == [("one two three <|endoftext|>", {"disallowed_special": ()})]


# ---- integration with Day 2 and the package --------------------------------------------


def test_estimating_a_day2_summary_prompt_and_the_effect_of_truncation():
    html = "<title>Big</title><h1>News</h1>" + "<p>" + "Rockets reached orbit today. " * 400 + "</p>"
    page = html_to_page(html)
    spec = ModelSpec(context_window=4096, input_per_mtok=0.5, output_per_mtok=1.5)
    small = estimate_call(build_messages(page, max_chars=500), spec, 300)
    large = estimate_call(build_messages(page, max_chars=6000), spec, 300)
    assert small.input_tokens < large.input_tokens
    assert small.fits
    assert not estimate_call(build_messages(page, max_chars=6000), ModelSpec(context_window=500), 300).fits


def test_package_exports_the_day3_api():
    for name in ("ModelSpec", "Estimate", "estimate_call", "trim_history", "heuristic_tokens", "load_specs"):
        assert hasattr(llm, name) and name in llm.__all__
    assert isinstance(estimate_cost(ModelSpec(10), 1, 1), Estimate)
