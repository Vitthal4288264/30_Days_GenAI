import dataclasses
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

import genai30
from genai30.agents import (
    AgentLog, Candidate, EnsembleAgent, EnsembleError, Estimate, Opportunity, Plan, PlanningAgent, deals_scan,
    format_plan, from_regressor, llm_estimator, load_seen, nonneg_weights, orchestrate, parse_dollars, planner_tools,
    save_seen, solve)
from genai30.agents.__main__ import main
from genai30.llm import ChatClient, LLMError, fake_transport
from genai30.pricing import MeanBaseline, RidgeBaseline, synthetic_items
from genai30.pricing.sample import PRODUCTS, TIERS
from genai30.tools.registry import fake_tool_transport, tool_call


def ticking(step=0.5, start=10.0):
    """A clock that moves ``step`` seconds every time it is read."""
    state = {"now": start - step}

    def clock():
        state["now"] += step
        return state["now"]

    return clock


# ---- the log ----------------------------------------------------------------------------------------------------

def test_entries_keep_their_order_and_the_time_since_the_log_began():
    log = AgentLog(clock=ticking(0.5))  # reading the clock to start the log is the first tick
    first = log.write("planner", "info", "one")
    second = log.write("ensemble", "warning", "two", why="x")
    assert [e.at for e in log.entries] == [0.5, 1.0]
    assert log.entries == [first, second]
    assert (second.agent, second.level, second.message, second.data) == ("ensemble", "warning", "two", {"why": "x"})


def test_a_level_must_be_one_of_three():
    log = AgentLog()
    for level in ("info", "warning", "error"):
        log.write("a", level, "ok")
    with pytest.raises(ValueError, match="level must be one of"):
        log.write("a", "debug", "no")
    assert len(log.entries) == 3


def test_data_may_use_the_names_agent_level_and_message():
    entry = AgentLog().write("a", "info", "msg", agent="x", level="y", message="z")
    assert entry.data == {"agent": "x", "level": "y", "message": "z"} and entry.message == "msg"


def test_an_entry_cannot_be_changed_after_it_is_written():
    entry = AgentLog().write("a", "info", "msg")
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.message = "other"


def test_bind_gives_each_agent_its_own_writer_on_the_same_log():
    log = AgentLog()
    planner, ensemble = log.bind("planner"), log.bind("ensemble")
    planner.info("a", n=1)
    ensemble.warning("b")
    planner.error("c")
    assert [(e.agent, e.level, e.message) for e in log.entries] == [
        ("planner", "info", "a"), ("ensemble", "warning", "b"), ("planner", "error", "c")]


def test_where_filters_by_agent_and_level():
    log = AgentLog()
    a, b = log.bind("a"), log.bind("b")
    a.info("1")
    b.info("2")
    a.error("3")
    assert [e.message for e in log.where(agent="a")] == ["1", "3"]
    assert [e.message for e in log.where(level="info")] == ["1", "2"]
    assert [e.message for e in log.where(agent="a", level="error")] == ["3"]
    assert len(log.where()) == 3 and log.where(agent="nobody") == []


def test_a_line_shows_time_agent_level_message_and_data():
    log = AgentLog(clock=ticking(0.5))
    entry = log.write("planner", "info", "scanned", found=3)
    assert entry.line() == '   0.50s  planner   info     scanned  {"found": 3}'
    assert log.write("planner", "info", "plain").line() == "   1.00s  planner   info     plain"
    assert log.format() == "\n".join(e.line() for e in log.entries)


def test_echo_sees_each_line_as_it_is_written():
    seen = []
    log = AgentLog(echo=seen.append)
    log.write("a", "info", "first")
    assert len(seen) == 1 and seen[0].endswith("first")
    log.write("a", "info", "second")
    assert len(seen) == 2


def test_jsonl_has_one_object_per_entry_and_keeps_text_readable():
    log = AgentLog(clock=ticking(1.0))
    log.write("a", "info", "café", path=Path("/tmp/x"), tags={1})
    log.write("b", "error", "boom")
    lines = log.to_jsonl().splitlines()
    assert len(lines) == 2 and "café" in lines[0]
    first = json.loads(lines[0])
    assert first == {"at": 1.0, "agent": "a", "level": "info", "message": "café", "data": {"path": "/tmp/x", "tags": "{1}"}}
    assert json.loads(lines[1])["data"] == {}
    assert AgentLog().to_jsonl() == ""


def test_save_writes_the_jsonl(tmp_path):
    log = AgentLog()
    log.write("a", "info", "x")
    log.save(tmp_path / "run.jsonl")
    assert (tmp_path / "run.jsonl").read_text(encoding="utf-8") == log.to_jsonl()


# ---- the weights ------------------------------------------------------------------------------------------------

def test_solve_a_small_system_and_one_that_needs_a_row_swap():
    assert solve([[2, 1], [1, 3]], [5, 10]) == pytest.approx([1.0, 3.0])
    assert solve([[0, 1], [1, 0]], [2, 3]) == pytest.approx([3.0, 2.0])
    assert solve([[1, 1, 1], [0, 2, 5], [2, 5, -1]], [6, -4, 27]) == pytest.approx([5.0, 3.0, -2.0])


def test_solve_refuses_a_system_with_no_single_answer():
    with pytest.raises(ValueError, match="no single solution"):
        solve([[1, 2], [2, 4]], [1, 2])
    with pytest.raises(ValueError, match="no single solution"):
        solve([[1e-8, 2e-8], [2e-8, 4e-8]], [1e-8, 2e-8])  # singular at any scale


def test_solve_does_not_mistake_small_numbers_for_zero():
    assert solve([[1e-14, 0], [0, 1e-14]], [1e-14, 2e-14]) == pytest.approx([1.0, 2.0])


def test_weights_recover_an_exact_blend_and_ignore_a_useless_column():
    a, b, c = [1, 2, 3, 4, 5], [5, 1, 4, 2, 3], [9, 9, 9, 9, 9]
    targets = [0.7 * x + 0.3 * y for x, y in zip(a, b)]
    got = nonneg_weights({"a": a, "b": b, "c": c}, targets)
    assert got["a"] == pytest.approx(0.7, abs=1e-3) and got["b"] == pytest.approx(0.3, abs=1e-3)
    assert got["c"] == pytest.approx(0.0, abs=1e-3)


def test_a_column_that_would_get_a_negative_weight_is_dropped():
    a, b = [1, 2, 3, 4], [2, 3, 1, 5]
    targets = [2 * x - y for x, y in zip(a, b)]  # the best unconstrained answer uses b with weight -1
    got = nonneg_weights({"a": a, "b": b}, targets)
    assert got["a"] == pytest.approx(1.0) and got["b"] == 0.0


def test_when_two_columns_are_negative_the_most_negative_one_is_dropped_first():
    # the first solve gives b and c negative weights; dropping the more negative one first leaves a and b
    a, b, c = [3, 4, 6, 4, 4], [5, 3, 9, 8, 2], [4, 9, 8, 1, 6]
    got = nonneg_weights({"a": a, "b": b, "c": c}, [4, 2, 3, 5, 1])
    assert got["c"] == 0.0
    assert got["a"] == pytest.approx(0.8529, abs=1e-3) and got["b"] == pytest.approx(0.1471, abs=1e-3)


def test_one_column_gets_all_the_weight_however_far_off_it_is():
    # a blend is a weighted mean: it is never scaled up or down to fit the targets
    assert nonneg_weights({"a": [1, 2, 3]}, [-1, -2, -3]) == pytest.approx({"a": 1.0})
    assert nonneg_weights({"a": [1, 2, 3]}, [100, 200, 300]) == pytest.approx({"a": 1.0})


def test_weights_are_never_negative_and_always_add_up_to_one():
    import random

    rng = random.Random(4)
    for _ in range(60):
        columns = {name: [rng.randint(1, 20) for _ in range(6)] for name in "abcd"}
        got = nonneg_weights(columns, [rng.randint(1, 40) for _ in range(6)])
        assert set(got) == set("abcd") and all(w >= 0 for w in got.values())
        assert sum(got.values()) == pytest.approx(1.0, abs=1e-9)


def test_two_identical_columns_share_the_weight():
    got = nonneg_weights({"a": [1, 2, 3], "b": [1, 2, 3]}, [1, 2, 3])
    assert got["a"] == pytest.approx(0.5) and got["b"] == pytest.approx(0.5)


def test_weights_add_up_to_one_and_name_every_column():
    got = nonneg_weights({"x": [1, 2, 3], "y": [3, 1, 2], "z": [-5, -5, -5]}, [2, 2, 3])
    assert set(got) == {"x", "y", "z"} and sum(got.values()) == pytest.approx(1.0)
    assert all(w >= 0 for w in got.values())


def test_the_units_of_the_columns_do_not_decide_whether_a_column_is_usable():
    thousands = nonneg_weights({"a": [1000.0, 2000.0, 3000.0, 4000.0], "b": [4000.0, 1000.0, 3000.0, 2000.0]},
                               [1000.0, 2000.0, 3000.0, 4000.0])
    assert thousands["a"] == pytest.approx(1.0, abs=1e-3)


def test_the_same_problem_in_millionths_gives_the_same_weights():
    a, b = [1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 1.0, 4.0, 2.0, 3.0]
    targets = [0.7 * x + 0.3 * y for x, y in zip(a, b)]
    big = nonneg_weights({"a": a, "b": b}, targets)
    small = nonneg_weights({"a": [x / 1e6 for x in a], "b": [x / 1e6 for x in b]}, [t / 1e6 for t in targets])
    assert small == pytest.approx(big, abs=1e-6)


@pytest.mark.parametrize("columns, targets, message", [
    ({"a": [0, 0, 0]}, [1, 2, 3], "every estimate is zero"),
    ({}, [1], "at least one column"),
    ({"a": [1, 2]}, [], "at least one column"),
    ({"a": [1, 2]}, [1, 2, 3], "as many values"),
    ({"a": [1, math.nan]}, [1, 2], "finite"),
    ({"a": [1, 2]}, [1, math.inf], "finite"),
])
def test_weights_that_cannot_be_fitted_say_why(columns, targets, message):
    with pytest.raises(ValueError, match=message):
        nonneg_weights(columns, targets)


# ---- the ensemble agent -----------------------------------------------------------------------------------------

def const(value):
    return lambda text: value


def boom(text):
    raise ValueError("boom")


def test_an_ensemble_needs_estimators_and_a_sensible_minimum():
    with pytest.raises(ValueError, match="at least one estimator"):
        EnsembleAgent({})
    for bad in (0, 3):
        with pytest.raises(ValueError, match="min_answers"):
            EnsembleAgent({"a": const(1), "b": const(2)}, min_answers=bad)


@pytest.mark.parametrize("weights", [
    {"a": 1},  # missing b
    {"a": 1, "b": 1, "c": 1},  # extra
    {"a": -1, "b": 2},
    {"a": math.nan, "b": 1},
    {"a": math.inf, "b": 1},
    {"a": True, "b": 1},
    {"a": "2", "b": 1},
    {"a": 0, "b": 0},
])
def test_bad_weights_are_refused_and_the_old_ones_stay(weights):
    agent = EnsembleAgent({"a": const(10), "b": const(20)})
    with pytest.raises(ValueError):
        agent.set_weights(weights)
    assert agent.weights == {"a": 1.0, "b": 1.0}
    with pytest.raises(ValueError):
        EnsembleAgent({"a": const(10), "b": const(20)}, weights=weights)


def test_the_answer_is_the_mean_unless_weights_say_otherwise():
    estimators = {"a": const(10), "b": const(20)}
    assert EnsembleAgent(estimators).estimate("x").price == 15.0
    assert EnsembleAgent(estimators, weights={"a": 3, "b": 1}).estimate("x").price == 12.5
    assert EnsembleAgent(estimators, weights={"a": 0, "b": 5}).estimate("x").price == 20.0


def test_every_estimator_gets_the_text_and_the_parts_are_kept():
    asked = []
    agent = EnsembleAgent({"a": lambda t: asked.append(("a", t)) or 10, "b": lambda t: asked.append(("b", t)) or 30})
    got = agent.estimate("a red kettle")
    assert asked == [("a", "a red kettle"), ("b", "a red kettle")]
    assert got == Estimate(20.0, {"a": 10.0, "b": 30.0}, {})
    assert got.spread == 20.0


def test_one_answer_has_no_spread():
    assert EnsembleAgent({"a": const(7)}).estimate("x").spread == 0.0


def test_an_estimator_that_raises_is_skipped_and_logged():
    agent = EnsembleAgent({"a": const(10), "b": boom, "c": const(30)})
    got = agent.estimate("x")
    assert got.price == 20.0 and got.parts == {"a": 10.0, "c": 30.0} and got.failed == {"b": "ValueError: boom"}
    warning = agent.record.where(level="warning")[0]
    assert (warning.agent, warning.message, warning.data) == ("ensemble", "b gave no estimate", {"why": "ValueError: boom"})


@pytest.mark.parametrize("answer", [math.nan, math.inf, -1.0, "abc", None, [1]])
def test_answers_that_are_not_prices_are_skipped(answer):
    got = EnsembleAgent({"good": const(10), "bad": const(answer)}).estimate("x")
    assert got.price == 10.0 and list(got.failed) == ["bad"]


def test_weights_are_shared_out_again_among_the_estimators_that_answered():
    agent = EnsembleAgent({"a": const(10), "b": const(20), "c": boom}, weights={"a": 1, "b": 1, "c": 2})
    assert agent.estimate("x").price == 15.0


def test_too_few_answers_raise_and_say_who_failed():
    agent = EnsembleAgent({"a": const(10), "b": boom}, min_answers=2)
    with pytest.raises(EnsembleError, match=r"1 of 2 estimators answered, 2 needed.*boom"):
        agent.estimate("x")
    assert agent.record.where(level="error")[0].message == "too few estimates"
    with pytest.raises(EnsembleError, match="0 of 1"):
        EnsembleAgent({"a": boom}).estimate("x")


def test_when_every_estimator_that_answered_has_weight_zero_the_mean_is_used():
    agent = EnsembleAgent({"a": boom, "b": const(10), "c": const(30)}, weights={"a": 1, "b": 0, "c": 0})
    assert agent.estimate("x").price == 20.0
    assert "equal weights" in agent.record.where(level="warning")[-1].message


def test_an_estimate_is_logged_with_rounded_parts():
    agent = EnsembleAgent({"a": const(10.126), "b": const(20)})
    agent.estimate("x")
    entry = agent.record.where(level="info")[-1]
    assert entry.message == "estimated" and entry.data == {"price": 15.06, "parts": {"a": 10.13, "b": 20.0}}


def test_an_ensemble_writes_to_the_log_it_is_given():
    log = AgentLog()
    EnsembleAgent({"a": const(1)}, log=log).estimate("x")
    assert len(log.entries) == 1


def blend_ensemble():
    return EnsembleAgent({"line": lambda t: float(t), "square": lambda t: float(t) ** 2, "flat": const(100.0)})


def test_fitted_weights_find_the_blend_that_made_the_prices():
    agent = blend_ensemble()
    texts = ["1", "2", "3", "4", "5"]
    prices = [0.6 * float(t) + 0.4 * float(t) ** 2 for t in texts]
    got = agent.fit_weights(texts, prices)
    assert got["line"] == pytest.approx(0.6, abs=1e-3) and got["square"] == pytest.approx(0.4, abs=1e-3)
    assert got["flat"] == pytest.approx(0.0, abs=1e-3)
    assert agent.weights == got
    assert agent.estimate("3").price == pytest.approx(0.6 * 3 + 0.4 * 9, abs=0.01)
    entry = agent.record.where(level="info")[0]
    assert entry.message == "fitted weights" and entry.data["examples"] == 5


@pytest.mark.parametrize("texts, prices, message", [
    ([], [], "non-zero"),
    (["1", "2"], [1.0], "non-zero"),
    (["1"], [-1.0], "not negative"),
    (["1"], [math.nan], "not negative"),
])
def test_fitting_needs_matching_usable_examples(texts, prices, message):
    agent = blend_ensemble()
    with pytest.raises(ValueError, match=message):
        agent.fit_weights(texts, prices)
    assert agent.weights == {"line": 1.0, "square": 1.0, "flat": 1.0}


def test_fitting_stops_at_an_estimator_that_cannot_answer_an_example():
    agent = EnsembleAgent({"a": lambda t: float(t), "b": lambda t: float(t) * 2})
    with pytest.raises(EnsembleError, match=r"text 2.*a.*could not convert"):
        agent.fit_weights(["1", "oops"], [1.0, 2.0])
    assert agent.weights == {"a": 1.0, "b": 1.0}


def test_a_baseline_from_day_22_works_as_an_estimator():
    items = synthetic_items(40, seed=3)
    texts, prices = [i["text"] for i in items], [i["price"] for i in items]
    median = MeanBaseline("median").fit(texts, prices)
    ridge = RidgeBaseline(log_target=True).fit(texts, prices)
    assert from_regressor(median)("anything at all") == median.predict(["x"])[0]
    assert from_regressor(ridge)(texts[0]) == ridge.predict([texts[0]])[0]


@pytest.mark.parametrize("reply, price", [
    ("$1,299.00", 1299.0), ("49.99", 49.99), (" 50 dollars.", 50.0), ("120 USD", 120.0), ("$20 or $20", 20.0),
    ("It costs about $279.", 279.0), ("USD 12", 12.0), ("The Aurora 27-inch monitor is $279", 279.0),
])
def test_one_price_is_found_in_a_reply(reply, price):
    assert parse_dollars(reply) == price


@pytest.mark.parametrize("reply", ["from $10 to $20", "It costs $279 (was $449).", "no idea", "", "10 20", "free"])
def test_a_reply_without_exactly_one_price_is_refused(reply):
    with pytest.raises(ValueError, match="expected one price"):
        parse_dollars(reply)


def test_a_chat_model_can_be_an_estimator():
    seen = []

    def transport(url, headers, payload):
        seen.append(payload)
        return {"choices": [{"message": {"role": "assistant", "content": "About $1,250.00"}}]}

    estimate = llm_estimator(ChatClient("ollama", model="m", transport=transport), system="You price laptops.")
    assert estimate("premium laptop") == 1250.0
    system, user = seen[0]["messages"]
    assert system == {"role": "system", "content": "You price laptops."}
    assert "premium laptop" in user["content"] and "just the price" in user["content"]


def test_a_chat_model_that_does_not_give_one_price_is_skipped_by_the_ensemble():
    client = ChatClient("ollama", model="m", transport=fake_transport("somewhere between $10 and $20"))
    got = EnsembleAgent({"fixed": const(40), "model": llm_estimator(client)}).estimate("x")
    assert got.price == 40.0 and "ValueError: expected one price" in got.failed["model"]


def test_a_failed_model_call_is_skipped_too():
    def down(url, headers, payload):
        raise LLMError("no network")

    got = EnsembleAgent({"fixed": const(40), "model": llm_estimator(ChatClient("ollama", model="m", transport=down))}).estimate("x")
    assert got.failed == {"model": "LLMError: no network"}


def rule(use_tier):
    """An estimator that knows what a product usually costs (and, if asked, what its tier does to the price)."""
    def estimate(text):
        words = text.split()  # whole words: "phone" must not match inside "headphones"
        for name, base in PRODUCTS.items():
            if name in words:
                return base * next((m for tier, m in TIERS.items() if use_tier and tier in words), 1.0)
        raise ValueError("no product in the text")
    return estimate


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fitted_weights_beat_equal_weights_on_prices_nobody_trained_on(seed):
    items = synthetic_items(300, seed=seed)
    small, held, test = items[:25], items[25:125], items[125:]
    texts, prices = [i["text"] for i in small], [i["price"] for i in small]
    estimators = {"median": from_regressor(MeanBaseline("median").fit(texts, prices)),
                  "ridge": from_regressor(RidgeBaseline(log_target=True).fit(texts, prices)),
                  "catalogue": rule(False), "tier rule": rule(True)}
    agent = EnsembleAgent(estimators)
    weights = agent.fit_weights([i["text"] for i in held], [i["price"] for i in held])

    def mae(predict):
        return statistics.fmean(abs(predict(i["text"]) - i["price"]) for i in test)

    equal = mae(lambda t: statistics.fmean(f(t) for f in estimators.values()))
    assert mae(lambda t: agent.estimate(t).price) < equal
    for item in test[:20]:
        got = agent.estimate(item["text"])
        assert min(got.parts.values()) - 1e-6 <= got.price <= max(got.parts.values()) + 1e-6  # a blend, never rescaled
    assert weights["median"] == pytest.approx(0.0, abs=1e-3)  # the worst estimator is muted
    assert sum(weights.values()) == pytest.approx(1.0)


# ---- the planning agent -----------------------------------------------------------------------------------------

def cand(n, price=100.0, text=None):
    return Candidate(f"Item {n}", text or f"desc {n}", float(price), f"https://x.example/{n}")


URL = "https://x.example/{}"
VALUES = {"desc 1": 400.0, "desc 2": 300.0, "desc 3": 60.0}  # what the estimator will say each description is worth
FEED = [cand(1, 100), cand(2, 200), cand(3, 50)]  # discounts 300, 100 and 10


def build(candidates=None, values=None, threshold=50.0, notify=None, **kw):
    sent = []
    table = dict(VALUES if values is None else values)
    ensemble = EnsembleAgent({"table": lambda text: table[text]})
    agent = PlanningAgent(lambda: list(FEED if candidates is None else candidates), ensemble,
                          notify or sent.append, threshold, **kw)
    return agent, sent


def test_a_discount_is_what_it_is_worth_minus_what_it_costs():
    found = Opportunity(cand(1, 100), Estimate(400.0, {"a": 400.0}, {}))
    assert found.discount == 300.0


def test_scan_returns_new_listings_and_logs_the_counts():
    agent, _ = build()
    assert [c.url for c in agent.scan()] == [URL.format(n) for n in (1, 2, 3)]
    entry = agent.record.where(agent="planner")[0]
    assert (entry.message, entry.data) == ("scanned", {"found": 3, "fresh": 3})


def test_scan_drops_listings_alerted_before_and_repeats_of_a_url():
    agent, _ = build(candidates=[cand(1), cand(2), cand(2, price=5), cand(3)], seen={URL.format(1)})
    fresh = agent.scan()
    assert [c.url for c in fresh] == [URL.format(2), URL.format(3)]
    assert fresh[0].price == 100.0  # the first listing of a url wins
    assert agent.record.entries[-1].data == {"found": 4, "fresh": 2}


def test_the_source_may_be_any_iterable():
    ensemble = EnsembleAgent({"table": lambda t: 1.0})
    agent = PlanningAgent(lambda: (cand(n) for n in (1, 2)), ensemble, lambda found: None)
    assert len(agent.scan()) == 2


def test_estimate_prices_a_scanned_listing_and_logs_it():
    agent, _ = build()
    agent.scan()
    found = agent.estimate(URL.format(1))
    assert (found.candidate, found.estimate.price, found.discount) == (FEED[0], 400.0, 300.0)
    entry = agent.record.where(agent="planner")[-1]
    assert entry.message == "priced"
    assert entry.data == {"url": URL.format(1), "listed": 100.0, "estimate": 400.0, "discount": 300.0, "spread": 0.0}


def test_estimate_refuses_a_url_that_was_not_scanned():
    agent, _ = build()
    with pytest.raises(ValueError, match="not in the last scan"):
        agent.estimate(URL.format(1))
    agent.scan()
    with pytest.raises(ValueError, match="not in the last scan"):
        agent.estimate("https://x.example/made-up")


def test_a_new_scan_forgets_the_old_one():
    agent, _ = build()
    agent.scan()
    agent.estimate(URL.format(1))
    agent.scan()
    with pytest.raises(ValueError, match="has not been priced"):
        agent.alert(URL.format(1))


def test_run_alerts_about_the_biggest_discount_once():
    agent, sent = build()
    plan = agent.run()
    assert [o.candidate.url for o in plan.ranked] == [URL.format(n) for n in (1, 2, 3)]
    assert [o.discount for o in plan.ranked] == [300.0, 100.0, 10.0]
    assert (plan.scanned, plan.fresh, plan.failed) == (3, 3, {})
    assert plan.alerted == plan.ranked[0] and sent == [plan.ranked[0]]
    assert agent.seen == {URL.format(1)}
    assert [e.message for e in agent.record.entries if e.agent == "planner"] == [
        "scanned", "priced", "priced", "priced", "alerted"]


def test_the_log_shows_every_agent_in_the_order_things_happened():
    agent, _ = build(candidates=[cand(1, 100)])
    agent.run()
    assert [(e.agent, e.message) for e in agent.record.entries] == [
        ("planner", "scanned"), ("ensemble", "estimated"), ("planner", "priced"), ("planner", "alerted")]


@pytest.mark.parametrize("estimate, alerted", [(150.0, False), (150.01, True), (149.0, False)])
def test_the_discount_must_be_more_than_the_threshold_not_equal_to_it(estimate, alerted):
    agent, sent = build(candidates=[cand(1, 100)], values={"desc 1": estimate}, threshold=50.0)
    plan = agent.run()
    assert (plan.alerted is not None) is alerted and len(sent) == int(alerted)
    assert len(plan.ranked) == 1


def test_nothing_is_alerted_when_no_discount_is_big_enough():
    agent, sent = build(threshold=1000.0)
    plan = agent.run()
    assert plan.alerted is None and sent == [] and agent.seen == set()
    entry = agent.record.entries[-1]
    assert (entry.message, entry.data) == ("nothing beat the threshold", {"threshold": 1000.0, "priced": 3})


def test_equal_discounts_keep_the_order_of_the_feed():
    agent, sent = build(candidates=[cand(1, 100), cand(2, 100), cand(3, 100)],
                        values={"desc 1": 300.0, "desc 2": 300.0, "desc 3": 300.0})
    plan = agent.run()
    assert [o.candidate.url for o in plan.ranked] == [URL.format(n) for n in (1, 2, 3)]
    assert sent[0].candidate.url == URL.format(1)


def test_a_listing_that_cannot_be_priced_is_reported_and_the_rest_go_on():
    agent, sent = build(values={"desc 2": 300.0, "desc 3": 60.0})  # nothing is known about "desc 1"
    plan = agent.run()
    assert list(plan.failed) == [URL.format(1)] and "0 of 1 estimators answered" in plan.failed[URL.format(1)]
    assert [o.candidate.url for o in plan.ranked] == [URL.format(2), URL.format(3)]
    assert sent[0].candidate.url == URL.format(2)


def test_an_empty_feed_is_not_an_error():
    agent, sent = build(candidates=[])
    assert agent.run() == Plan(0, 0, [], {}, None) and sent == []


def test_the_next_run_does_not_repeat_an_alert_and_alerts_the_next_best_deal():
    agent, sent = build()
    assert agent.run().alerted.candidate.url == URL.format(1)
    second = agent.run()
    assert (second.scanned, second.fresh) == (3, 2) and second.alerted.candidate.url == URL.format(2)
    third = agent.run()  # only the 10-dollar deal is left, and it does not beat the threshold
    assert (third.fresh, third.alerted) == (1, None)
    assert [s.candidate.url for s in sent] == [URL.format(1), URL.format(2)]


def test_the_set_of_seen_urls_belongs_to_the_caller():
    seen = set()
    agent, _ = build(seen=seen)
    assert agent.seen is seen
    agent.run()
    assert seen == {URL.format(1)}


def test_a_failed_notification_is_logged_raised_and_tried_again_next_run():
    broken = {"on": True}

    def notify(found):
        if broken["on"]:
            raise RuntimeError("smtp is down")

    agent, _ = build(notify=notify)
    with pytest.raises(RuntimeError, match="smtp is down"):
        agent.run()
    assert agent.seen == set()
    assert agent.record.where(level="error")[0].data == {"url": URL.format(1), "why": "RuntimeError: smtp is down"}
    broken["on"] = False
    assert agent.run().alerted.candidate.url == URL.format(1) and agent.seen == {URL.format(1)}


def priced(agent, *numbers):
    agent.scan()
    for n in numbers:
        agent.estimate(URL.format(n))


def test_an_alert_is_refused_below_the_threshold_and_nothing_is_sent():
    agent, sent = build()
    priced(agent, 3)
    with pytest.raises(ValueError, match=r"discount \$10.00 does not beat the threshold \$50.00"):
        agent.alert(URL.format(3))
    assert sent == [] and agent.seen == set()
    assert agent.record.where(level="warning")[-1].message == "alert refused"


def test_a_refusal_writes_a_negative_discount_as_minus_dollars():
    agent, _ = build(candidates=[cand(1, 100)], values={"desc 1": 90.0})
    priced(agent, 1)
    with pytest.raises(ValueError, match=r"discount -\$10.00 does not beat the threshold \$50.00"):
        agent.alert(URL.format(1))


def test_an_alert_exactly_at_the_threshold_is_refused_too():
    agent, sent = build(candidates=[cand(1, 100)], values={"desc 1": 150.0}, threshold=50.0)
    priced(agent, 1)
    with pytest.raises(ValueError, match="does not beat"):
        agent.alert(URL.format(1))
    assert sent == []


def test_an_alert_needs_a_priced_listing_and_is_sent_only_once():
    agent, sent = build()
    agent.scan()
    with pytest.raises(ValueError, match="has not been priced"):
        agent.alert(URL.format(1))
    agent.estimate(URL.format(1))
    agent.alert(URL.format(1))
    with pytest.raises(ValueError, match="already alerted"):
        agent.alert(URL.format(1))
    assert len(sent) == 1


def test_only_max_alerts_alerts_are_sent_per_run():
    agent, sent = build()
    priced(agent, 1, 2)
    agent.alert(URL.format(1))
    with pytest.raises(ValueError, match=r"already sent 1 alert\(s\); the limit is 1"):
        agent.alert(URL.format(2))
    agent.start()  # a new run begins with a clean count
    agent.alert(URL.format(2))
    assert len(sent) == 2
    roomy, sent = build(max_alerts=2)
    priced(roomy, 1, 2)
    roomy.alert(URL.format(1))
    roomy.alert(URL.format(2))
    assert len(sent) == 2


@pytest.mark.parametrize("kw", [{"threshold": math.nan}, {"threshold": math.inf}, {"max_alerts": 0}])
def test_a_planner_needs_a_finite_threshold_and_room_for_an_alert(kw):
    with pytest.raises(ValueError):
        build(**kw)


def test_a_planner_can_have_its_own_log():
    own = AgentLog()
    agent, _ = build(log=own)
    agent.run()
    assert {e.agent for e in own.entries} == {"planner"} and any(e.agent == "ensemble" for e in agent.ensemble.record.entries)


def test_the_plan_is_printed_with_a_star_on_the_alerted_deal():
    agent, _ = build(values={"desc 2": 300.0, "desc 3": 60.0})
    text = format_plan(agent.run())
    lines = text.splitlines()
    assert lines[0] == "scanned 3, new 3, priced 2, failed 1"
    assert lines[1].startswith("* ") and "Item 2" in lines[1] and "+100.00" in lines[1]
    assert lines[2].startswith("  ") and "Item 3" in lines[2]
    assert lines[3].startswith(f"  could not price {URL.format(1)}")


# ---- seen urls on disk ------------------------------------------------------------------------------------------

def test_seen_urls_survive_a_round_trip(tmp_path):
    path = tmp_path / "seen.json"
    assert load_seen(path) == set()
    save_seen(path, {"https://b.example", "https://a.example"})
    assert json.loads(path.read_text()) == ["https://a.example", "https://b.example"] and path.read_text().endswith("\n")
    assert load_seen(path) == {"https://a.example", "https://b.example"}


@pytest.mark.parametrize("text", ['{"a": 1}', "[1, 2]", "not json", '"https://a.example"'])
def test_a_seen_file_that_is_not_a_list_of_urls_is_refused(tmp_path, text):
    path = tmp_path / "seen.json"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_seen(path)


# ---- tool orchestration -----------------------------------------------------------------------------------------

def scripted(*replies):
    transport = fake_tool_transport(*replies)
    return ChatClient("ollama", model="test-model", transport=transport), transport


def call(name, number=1, **arguments):
    return tool_call(name, arguments, f"call-{name}-{number}")


def test_the_three_steps_are_offered_as_tools_with_their_arguments_described():
    agent, _ = build()
    registry = planner_tools(agent)
    specs = {s["function"]["name"]: s["function"] for s in registry.schemas()}
    assert list(specs) == ["scan_for_deals", "estimate_price", "send_alert"]
    assert specs["scan_for_deals"]["parameters"]["properties"] == {}
    estimate = specs["estimate_price"]["parameters"]
    assert estimate["required"] == ["url"] and estimate["properties"]["url"]["type"] == "string"
    assert estimate["properties"]["url"]["description"] == "The url of a listing returned by scan_for_deals."
    assert "threshold" in specs["send_alert"]["description"]


def test_the_tools_run_the_same_steps_and_return_text_the_model_can_use():
    agent, sent = build()
    registry = planner_tools(agent)
    ok, text = registry.execute("scan_for_deals")
    assert ok and json.loads(text) == [{"title": f"Item {c.url[-1]}", "price": c.price, "url": c.url} for c in FEED]
    ok, text = registry.execute("estimate_price", {"url": URL.format(1)})
    assert ok and json.loads(text) == {"estimate": 400.0, "listed_price": 100.0, "discount": 300.0, "estimators_disagree_by": 0.0}
    ok, text = registry.execute("send_alert", json.dumps({"url": URL.format(1)}))
    assert ok and text == "alert sent for Item 1" and len(sent) == 1


def test_a_refused_step_comes_back_as_an_error_the_model_can_read():
    agent, sent = build()
    registry = planner_tools(agent)
    ok, text = registry.execute("estimate_price", {"url": URL.format(1)})
    assert not ok and "not in the last scan" in json.loads(text)["error"]
    registry.execute("scan_for_deals")
    registry.execute("estimate_price", {"url": URL.format(3)})
    ok, text = registry.execute("send_alert", {"url": URL.format(3)})
    assert not ok and "does not beat the threshold" in json.loads(text)["error"] and sent == []


def test_a_model_can_run_the_whole_job():
    agent, sent = build()
    client, transport = scripted(
        [call("scan_for_deals")],
        [call("estimate_price", 1, url=URL.format(1)), call("estimate_price", 2, url=URL.format(2))],
        [call("send_alert", url=URL.format(1))],
        "I alerted you about Item 1, worth about $400.")
    run = orchestrate(client, agent)
    assert run.answer == "I alerted you about Item 1, worth about $400." and run.rounds == 4
    assert [c.name for c in run.calls] == ["scan_for_deals", "estimate_price", "estimate_price", "send_alert"]
    assert all(c.ok for c in run.calls)
    assert [s.candidate.url for s in sent] == [URL.format(1)] and agent.seen == {URL.format(1)}
    first = transport.seen[0]
    assert [t["function"]["name"] for t in first["tools"]] == ["scan_for_deals", "estimate_price", "send_alert"]
    assert "more than $50.00" in first["messages"][0]["content"]
    results = [json.loads(m["content"]) for m in transport.seen[2]["messages"] if m["role"] == "tool"][1:]
    assert [r["discount"] for r in results] == [300.0, 100.0]


def test_the_log_records_what_the_model_did_through_the_steps():
    agent, _ = build()
    client, _ = scripted([call("scan_for_deals")], [call("estimate_price", url=URL.format(1))],
                         [call("send_alert", url=URL.format(1))], "Done.")
    orchestrate(client, agent)
    messages = [e.message for e in agent.record.entries]
    assert messages == ["model takes over", "scanned", "estimated", "priced", "alerted", "model finished"]
    finished = agent.record.entries[-1].data
    assert finished["rounds"] == 4 and finished["tools"] == ["scan_for_deals", "estimate_price", "send_alert"]
    assert finished["answer"] == "Done."


def test_a_model_cannot_alert_about_a_deal_that_does_not_beat_the_threshold():
    agent, sent = build()
    client, transport = scripted(
        [call("scan_for_deals")], [call("estimate_price", url=URL.format(3))], [call("send_alert", url=URL.format(3))],
        "Nothing good enough.")
    run = orchestrate(client, agent)
    assert [c.ok for c in run.calls] == [True, True, False]
    assert sent == [] and agent.seen == set()
    told = json.loads(transport.seen[3]["messages"][-1]["content"])["error"]
    assert "does not beat the threshold" in told
    assert agent.record.where(level="warning")[0].message == "alert refused"


def test_a_model_that_skips_a_step_is_told_what_to_do_first():
    agent, _ = build()
    client, transport = scripted([call("estimate_price", url=URL.format(1))], [call("scan_for_deals")],
                                 [call("estimate_price", url=URL.format(1))], [call("send_alert", url=URL.format(1))], "ok")
    run = orchestrate(client, agent)
    assert [c.ok for c in run.calls] == [False, True, True, True]
    assert "call scan first" in json.loads(transport.seen[1]["messages"][-1]["content"])["error"]


def test_a_model_cannot_alert_twice_in_one_run_even_by_scanning_again():
    agent, sent = build()
    client, _ = scripted(
        [call("scan_for_deals")], [call("estimate_price", 1, url=URL.format(1)), call("estimate_price", 2, url=URL.format(2))],
        [call("send_alert", 1, url=URL.format(1))], [call("send_alert", 2, url=URL.format(2))],
        [call("scan_for_deals", 2)], [call("estimate_price", 3, url=URL.format(2)), ], [call("send_alert", 3, url=URL.format(2))],
        "Done.")
    run = orchestrate(client, agent, max_rounds=10)
    assert [c.ok for c in run.calls if c.name == "send_alert"] == [True, False, False]
    assert len(sent) == 1


def test_a_second_model_run_starts_with_a_clean_alert_count_and_remembers_what_was_sent():
    agent, sent = build()
    first, _ = scripted([call("scan_for_deals")], [call("estimate_price", url=URL.format(1))], [call("send_alert", url=URL.format(1))], "a")
    orchestrate(first, agent)
    second, _ = scripted([call("scan_for_deals")], [call("estimate_price", url=URL.format(2))], [call("send_alert", url=URL.format(2))], "b")
    run = orchestrate(second, agent)
    assert [c.ok for c in run.calls] == [True, True, True]
    assert [s.candidate.url for s in sent] == [URL.format(1), URL.format(2)]


def test_a_model_that_never_stops_calling_tools_is_cut_off_and_logged():
    agent, sent = build()
    client, _ = scripted(*[[call("scan_for_deals", n)] for n in range(1, 5)])
    with pytest.raises(LLMError, match="still calling tools after 3 requests"):
        orchestrate(client, agent, max_rounds=3)
    assert agent.record.where(level="error")[0].message == "model run failed" and sent == []


def test_a_model_that_is_down_is_logged_and_the_error_reaches_the_caller():
    agent, _ = build()
    with pytest.raises(LLMError, match="no replies left"):
        orchestrate(scripted()[0], agent)
    assert agent.record.where(level="error")[0].data["why"] == "the fake model has no replies left"


def test_request_options_reach_the_model():
    agent, _ = build()
    client, transport = scripted("Nothing to do.")
    orchestrate(client, agent, temperature=0)
    assert transport.seen[0]["temperature"] == 0


# ---- the Day 28 scanner as a source (needs pydantic) -------------------------------------------------------------

LISTINGS = [
    ("Aurora 27-inch monitor", "premium monitor wireless new", "https://deals.example.com/p/1"),
    ("Tessel keyboard", "budget keyboard black", "https://deals.example.com/p/2"),
    ("Nimbus headphones", "standard headphones boxed", "https://deals.example.com/p/3"),
]


def deal_json(*numbers, price="$199.00"):
    return json.dumps({"deals": [{"title": LISTINGS[n - 1][0], "summary": "A fair price today.", "price": price,
                                  "url": LISTINGS[n - 1][2]} for n in numbers]})


@pytest.fixture
def day28():
    pytest.importorskip("pydantic")
    from genai30.deals.scanner import Listing
    from genai30.deals.structured import ScriptedTransport
    return [Listing(*row) for row in LISTINGS], ScriptedTransport


def test_the_deal_scanner_feeds_the_planner_with_each_listings_own_text(day28):
    listings, Scripted = day28
    transport = Scripted([deal_json(1, 3, price="$199.00")])
    client = ChatClient("ollama", model="m", transport=transport)
    found = deals_scan(client, listings, limit=2)()
    assert found == [Candidate("Aurora 27-inch monitor", "premium monitor wireless new", 199.0, LISTINGS[0][2]),
                     Candidate("Nimbus headphones", "standard headphones boxed", 199.0, LISTINGS[2][2])]
    assert "Pick the 2 best deals" in transport.calls[0]["messages"][1]["content"]


def test_the_scanner_s_retry_still_applies_inside_the_planner_source(day28):
    listings, Scripted = day28
    bad = json.dumps({"deals": [{"title": "Made up", "summary": "Not in the feed.", "price": 5, "url": "https://deals.example.com/p/99"}]})
    transport = Scripted([bad, deal_json(2)])
    found = deals_scan(ChatClient("ollama", model="m", transport=transport), listings, retries=1)()
    assert [c.url for c in found] == [LISTINGS[1][2]] and len(transport.calls) == 2


def test_a_scanner_that_never_complies_stops_the_run_before_any_alert(day28):
    listings, Scripted = day28
    from genai30.deals.structured import StructuredOutputError
    client = ChatClient("ollama", model="m", transport=Scripted(["no"] * 5))
    sent = []
    agent = PlanningAgent(deals_scan(client, listings, retries=1), EnsembleAgent({"a": const(100)}), sent.append)
    with pytest.raises(StructuredOutputError):
        agent.run()
    assert sent == []


def test_scanner_ensemble_and_planner_work_together(day28):
    listings, Scripted = day28
    transport = Scripted([deal_json(1, 2, price="$100.00")])
    client = ChatClient("ollama", model="m", transport=transport)
    worth = {"premium monitor wireless new": 450.0, "budget keyboard black": 120.0}
    sent = []
    agent = PlanningAgent(deals_scan(client, listings), EnsembleAgent({"table": lambda t: worth[t]}), sent.append, 50.0)
    plan = agent.run()
    assert [o.discount for o in plan.ranked] == [350.0, 20.0]
    assert sent[0].candidate.title == "Aurora 27-inch monitor" and plan.alerted == sent[0]


# ---- the command line -------------------------------------------------------------------------------------------

@pytest.fixture
def files(tmp_path):
    feed = tmp_path / "feed.json"
    feed.write_text(json.dumps([{"title": t, "description": d, "url": u} for t, d, u in LISTINGS]))
    prices = tmp_path / "prices.jsonl"
    prices.write_text("\n".join(json.dumps({"text": i["text"], "price": i["price"]}) for i in synthetic_items(60, seed=5)) + "\n")
    return feed, prices


def run_cli(files, transport, *extra, capsys):
    feed, prices = files
    code = main([str(feed), str(prices), "--model", "m", *extra], transport=transport)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_the_command_alerts_about_a_deal_and_remembers_it(day28, files, tmp_path, capsys):
    _, Scripted = day28
    seen, log = tmp_path / "seen.json", tmp_path / "run.jsonl"
    code, out, err = run_cli(files, Scripted([deal_json(1, 2, price="$300.00")]), "--seen", str(seen), "--log", str(log), capsys=capsys)
    assert code == 0 and err == ""
    lines = out.splitlines()
    assert lines[0].startswith("weights: median ") and "ridge " in lines[0]
    assert lines[1].startswith("ALERT: Aurora 27-inch monitor is $300.00, worth about $") and lines[2].strip() == LISTINGS[0][2]
    assert lines[3] == "scanned 2, new 2, priced 2, failed 0" and lines[4].startswith("* listed $   300.00")
    assert json.loads(seen.read_text()) == [LISTINGS[0][2]]
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["message"] for e in entries].count("alerted") == 1 and {e["agent"] for e in entries} == {"ensemble", "planner"}


def test_a_second_run_with_the_same_seen_file_does_not_alert_again(day28, files, tmp_path, capsys):
    _, Scripted = day28
    seen = tmp_path / "seen.json"
    run_cli(files, Scripted([deal_json(1, price="$300.00")]), "--seen", str(seen), capsys=capsys)
    code, out, _ = run_cli(files, Scripted([deal_json(1, price="$300.00")]), "--seen", str(seen), capsys=capsys)
    assert code == 0 and "ALERT" not in out and "scanned 1, new 0" in out


def test_a_deal_that_is_not_cheap_enough_sends_no_alert_and_writes_an_empty_seen_file(day28, files, tmp_path, capsys):
    _, Scripted = day28
    seen = tmp_path / "seen.json"
    code, out, _ = run_cli(files, Scripted([deal_json(2, price="$900.00")]), "--seen", str(seen), capsys=capsys)
    assert code == 0 and "ALERT" not in out and json.loads(seen.read_text()) == []


def test_the_threshold_and_the_limit_reach_the_planner_and_the_scanner(day28, files, capsys):
    _, Scripted = day28
    transport = Scripted([deal_json(1, price="$300.00")])
    code, out, _ = run_cli(files, transport, "--threshold", "100000", "--limit", "1", capsys=capsys)
    assert code == 0 and "ALERT" not in out and "Pick the 1 best deals" in transport.calls[0]["messages"][1]["content"]


def test_the_log_can_be_followed_live_on_stderr(day28, files, capsys):
    _, Scripted = day28
    code, _, err = run_cli(files, Scripted([deal_json(1, price="$300.00")]), "--verbose", capsys=capsys)
    assert code == 0 and "planner" in err and "alerted" in err and "fitted weights" in err


def test_the_model_can_be_a_third_estimator(day28, files, capsys):
    # 12 held-back records are priced to fit the weights, then the scan, then one call to price the one deal found
    transport = fake_tool_transport(*["$1,000.00"] * 12, deal_json(1, price="$300.00"), "$1,000.00")
    code, out, _ = run_cli(files, transport, "--llm-estimate", capsys=capsys)
    assert code == 0 and out.splitlines()[0].startswith("weights: median ") and "model " in out.splitlines()[0]
    assert len(transport.seen) == 14 and "ALERT: Aurora 27-inch monitor" in out


def test_the_model_can_drive_the_whole_run_from_the_command_line(day28, files, capsys):
    transport = fake_tool_transport(
        [call("scan_for_deals")], deal_json(1, price="$300.00"),
        [call("estimate_price", url=LISTINGS[0][2])], [call("send_alert", url=LISTINGS[0][2])], "I sent one alert.")
    code, out, _ = run_cli(files, transport, "--orchestrate", capsys=capsys)
    assert code == 0 and out.splitlines()[-1] == "I sent one alert." and "ALERT: Aurora 27-inch monitor" in out


def test_every_fifth_record_is_held_back_for_the_weights_and_never_trained_on(files):
    from genai30.agents.__main__ import _training_data

    _, prices = files
    records = [json.loads(line) for line in prices.read_text().splitlines()]
    (fit_x, fit_y), (held_x, held_y) = _training_data(str(prices), "text", "price")
    assert len(fit_x) == 48 and len(held_x) == 12
    assert held_x == [r["text"] for r in records[::5]] and held_y == [r["price"] for r in records[::5]]
    rest = [r for n, r in enumerate(records) if n % 5]
    assert fit_x == [r["text"] for r in rest] and fit_y == [r["price"] for r in rest]


@pytest.mark.parametrize("what", ["no feed file", "too few prices", "broken jsonl", "bad price", "no model"])
def test_setup_problems_exit_with_one_and_say_what_is_wrong(day28, files, tmp_path, capsys, monkeypatch, what):
    _, Scripted = day28
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    feed, prices = files
    extra = []
    if what == "no feed file":
        feed = tmp_path / "nope.json"
    elif what == "too few prices":
        prices.write_text(prices.read_text().splitlines()[0] + "\n")
    elif what == "broken jsonl":
        prices.write_text(prices.read_text() + "{not json}\n")
    elif what == "bad price":
        prices.write_text(json.dumps({"text": "x", "price": "free"}) + "\n" + prices.read_text())
    transport = Scripted([deal_json(1)])
    argv = [str(feed), str(prices), *(["--provider", "openai"] if what == "no model" else ["--model", "m"]), *extra]
    assert main(argv, transport=transport) == 1
    out = capsys.readouterr()
    assert out.err.startswith("failed: ") and "ALERT" not in out.out
    expected = {"no feed file": "No such file", "too few prices": "at least 10", "broken jsonl": "line 61",
                "bad price": "record 1", "no model": "no model"}[what]
    assert expected in out.err


def test_a_scanner_that_never_complies_exits_with_one_and_keeps_the_seen_file_as_it_was(day28, files, tmp_path, capsys):
    _, Scripted = day28
    seen = tmp_path / "seen.json"
    code, out, err = run_cli(files, Scripted(["nope"] * 5), "--seen", str(seen), capsys=capsys)
    assert code == 1 and "no valid DealSelection" in err and "ALERT" not in out and not seen.exists()


def test_an_unknown_provider_is_a_usage_error(files):
    feed, prices = files
    with pytest.raises(SystemExit) as caught:
        main([str(feed), str(prices), "--provider", "nowhere"])
    assert caught.value.code == 2


def run_python(code, *, hide_pydantic=False):
    source = str(Path(genai30.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": source}
    prefix = "import sys; sys.modules['pydantic'] = None\n" if hide_pydantic else ""
    return subprocess.run([sys.executable, "-c", prefix + code], capture_output=True, text=True, env=env)


def test_importing_the_package_does_not_need_pydantic():
    probe = run_python("import sys, genai30.agents; print('pydantic' in sys.modules)")
    assert probe.stdout.strip() == "False"
    blocked = run_python("import genai30.agents, genai30.agents.__main__; print('ok')", hide_pydantic=True)
    assert blocked.stdout.strip() == "ok"


def test_the_help_text_works_without_pydantic():
    source = str(Path(genai30.__file__).resolve().parent.parent)
    help_text = subprocess.run([sys.executable, "-m", "genai30.agents", "--help"], capture_output=True, text=True,
                               env={**os.environ, "PYTHONPATH": source})
    assert help_text.returncode == 0 and "price each deal with an ensemble" in help_text.stdout


def test_without_pydantic_the_command_says_how_to_get_it(files):
    feed, prices = files
    result = run_python(f"from genai30.agents.__main__ import main; raise SystemExit(main({[str(feed), str(prices), '--model', 'm']!r}))",
                        hide_pydantic=True)
    assert result.returncode == 1 and "pip install -e .[structured]" in result.stderr
