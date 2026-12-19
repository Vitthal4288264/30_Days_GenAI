import io
import json
import urllib.error

import pytest

from genai30.curation.pipeline import write_jsonl
from genai30.finetune import (JobError, JobState, TransientError, build_examples, format_state, http_fetcher,
                              inspect_example, parse_job, validate_file, validate_lines, wait)
from genai30.finetune.__main__ import main
from genai30.pricing import synthetic_items


def example(*pairs, **extra):
    return {"messages": [{"role": role, "content": content} for role, content in pairs], **extra}


GOOD = example(("system", "Estimate prices."), ("user", "A steel water bottle"), ("assistant", "Price is $12.00"))


def lines(*examples):
    return [json.dumps(item) for item in examples]


def messages_of(*items):
    return {"messages": list(items)}


# ---------- build_examples ----------

def test_build_examples_shape_with_and_without_system():
    records = [{"text": "a lamp", "price": 9.5}]
    with_system = build_examples(records, prompt="How much?\n{text}", answer="Price is ${price:.2f}", system="Be brief.")
    assert with_system == [messages_of({"role": "system", "content": "Be brief."},
                                       {"role": "user", "content": "How much?\na lamp"},
                                       {"role": "assistant", "content": "Price is $9.50"})]
    without = build_examples(records, prompt="{text}", answer="{price}")
    assert [m["role"] for m in without[0]["messages"]] == ["user", "assistant"]


def test_build_examples_names_the_bad_record():
    with pytest.raises(ValueError, match="record 2: cannot fill the template"):
        build_examples([{"text": "a", "price": 1}, {"text": "b"}], prompt="{text}", answer="{price}")
    with pytest.raises(ValueError, match="record 1"):
        build_examples([{"text": "a", "price": "cheap"}], prompt="{text}", answer="{price:.2f}")


# ---------- validate ----------

def test_a_good_file_is_ok_and_counts_tokens():
    report = validate_lines(lines(GOOD, GOOD.copy()), min_examples=1)
    assert report.examples == 2 and report.valid == 2 and report.ok
    assert report.tokens > report.trained_tokens > 0
    assert report.warnings and "same messages as line 1" in report.warnings[0].message


def test_trained_tokens_only_count_assistant_text():
    short = example(("user", "x " * 50), ("assistant", "yes"))
    long = example(("user", "x"), ("assistant", "yes " * 50))
    a, b = (validate_lines(lines(item), min_examples=0) for item in (short, long))
    assert b.trained_tokens > a.trained_tokens
    assert a.tokens > a.trained_tokens


def test_weight_zero_keeps_the_message_out_of_the_loss():
    both = messages_of({"role": "user", "content": "q"}, {"role": "assistant", "content": "first answer"},
                       {"role": "user", "content": "q2"}, {"role": "assistant", "content": "second", "weight": 0})
    plain = {"messages": [dict(m) for m in both["messages"]]}
    del plain["messages"][-1]["weight"]
    weighted, unweighted = (validate_lines(lines(item), min_examples=0) for item in (both, plain))
    assert 0 < weighted.trained_tokens < unweighted.trained_tokens
    zero = messages_of({"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "weight": 0})
    report = validate_lines(lines(zero), min_examples=0)
    assert report.ok and report.trained_tokens == 0
    assert "weight 0" in report.warnings[0].message


@pytest.mark.parametrize("weight", [2, -1, True, 0.5, "1", None])
def test_bad_weights_are_errors(weight):
    item = messages_of({"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "weight": weight})
    report = validate_lines(lines(item), min_examples=0)
    assert not report.ok and "weight must be 0 or 1" in report.errors[0].message


def test_weight_on_a_user_message_is_an_error():
    item = messages_of({"role": "user", "content": "q", "weight": 1}, {"role": "assistant", "content": "a"})
    assert "only on assistant" in validate_lines(lines(item), min_examples=0).errors[0].message


def test_bad_lines_are_named_by_number_and_blank_lines_are_skipped():
    text = [json.dumps(GOOD), "", "{not json", "   ", json.dumps(GOOD), "[1, 2]", '{"messages": NaN}']
    report = validate_lines(text, min_examples=0)
    assert report.examples == 5 and report.valid == 2
    by_line = {issue.line: issue.message for issue in report.errors}
    assert set(by_line) == {3, 6, 7}
    assert by_line[3].startswith("not JSON") and 'non-empty "messages"' in by_line[6] and "NaN" in by_line[7]


@pytest.mark.parametrize("item, fragment", [
    ({}, '"messages"'),
    ({"messages": []}, '"messages"'),
    ({"messages": "hi"}, '"messages"'),
    (messages_of("just text"), "not an object"),
    (messages_of({"role": "robot", "content": "x"}), "role 'robot'"),
    (messages_of({"content": "x"}), "role None"),
    (messages_of({"role": "user", "content": ""}, {"role": "assistant", "content": "a"}), "non-empty string"),
    (messages_of({"role": "user", "content": "q"}, {"role": "assistant", "content": "   "}), "non-empty string"),
    (messages_of({"role": "user", "content": ["q"]}, {"role": "assistant", "content": "a"}), "non-empty string"),
    (example(("user", "q")), "no assistant message"),
])
def test_structural_errors(item, fragment):
    report = validate_lines(lines(item), min_examples=0)
    assert not report.ok and report.valid == 0
    assert any(fragment in issue.message for issue in report.errors)


@pytest.mark.parametrize("item, fragment", [
    (example(("user", "q"), ("system", "late"), ("assistant", "a")), "not the first"),
    (example(("assistant", "hi"), ("user", "q"), ("assistant", "a")), "first turn"),
    (example(("user", "q"), ("user", "again"), ("assistant", "a")), "in a row"),
    (example(("user", "q"), ("assistant", "a"), ("user", "more")), "ends with a user message"),
    (messages_of({"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "tool": 1}), "unknown key"),
])
def test_warnings_do_not_make_a_file_fail(item, fragment):
    report = validate_lines(lines(item), min_examples=0)
    assert report.ok and report.valid == 1
    assert any(fragment in issue.message for issue in report.warnings)


def test_the_token_limit_is_an_error_and_the_counter_is_pluggable():
    big = example(("user", "word " * 200), ("assistant", "ok"))
    assert "over the 50 limit" in validate_lines(lines(big), max_tokens=50, min_examples=0).errors[0].message
    assert validate_lines(lines(big), max_tokens=10_000, min_examples=0).ok
    by_character = validate_lines(lines(GOOD), min_examples=0, counter=len)
    assert by_character.trained_tokens == len("Price is $12.00")
    assert by_character.tokens > by_character.trained_tokens


def test_too_few_examples_is_a_file_level_error():
    report = validate_lines(lines(GOOD, example(("user", "q"))), min_examples=5)
    assert any(issue.line == 0 and "at least 5" in issue.message for issue in report.errors)
    assert not validate_lines([], min_examples=1).ok
    assert validate_lines([], min_examples=0).ok


def test_option_checks():
    for options in ({"max_tokens": 0}, {"min_examples": -1}):
        with pytest.raises(ValueError):
            validate_lines([], **options)


def test_cost_estimate():
    report = validate_lines(lines(GOOD), min_examples=0, counter=len)
    assert report.cost(3, 8.0) == pytest.approx(len("Price is $12.00") * 3 * 8.0 / 1_000_000)
    assert report.cost(1, 0) == 0
    for bad in ((0, 1.0), (1, -1.0)):
        with pytest.raises(ValueError):
            report.cost(*bad)


def test_format_lists_errors_first_and_caps_the_list():
    bad = example(("user", "q"))
    report = validate_lines(lines(GOOD, GOOD) + lines(*[bad] * 30), min_examples=0)
    text = report.format(limit=5)
    assert text.splitlines()[0].startswith("32 examples, 2 usable; 30 error(s), 1 warning(s)")
    assert "... and 26 more" in text and "line 3:" in text and "same messages" not in text


def test_inspect_example_directly():
    assert inspect_example(GOOD)[:2] == ([], [])
    assert inspect_example("nope")[0]


def test_validate_file_handles_bom_and_unicode_line_separators(tmp_path):
    odd = example(("user", "line one\u2028line two"), ("assistant", "ünïcode ✓"))
    path = tmp_path / "train.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + (json.dumps(odd, ensure_ascii=False) + "\n").encode("utf-8"))
    report = validate_file(path, min_examples=1)
    assert report.ok and report.examples == 1


def test_price_records_become_a_valid_training_file(tmp_path):
    items = synthetic_items(30, seed=3)
    examples = build_examples(items, system="Estimate the price in dollars.", prompt="{text}",
                              answer="Price is ${price:.2f}")
    path = tmp_path / "train.jsonl"
    write_jsonl(path, examples)
    report = validate_file(path)
    assert report.ok and report.valid == 30


# ---------- parse_job ----------

def test_parse_job_reads_the_common_fields():
    state = parse_job({"id": "ftjob-1", "status": "succeeded", "model": "base", "fine_tuned_model": "ft:base:me",
                       "trained_tokens": 1234, "error": {}})
    assert state == JobState("ftjob-1", "succeeded", "base", "ft:base:me", 1234, None)
    assert state.finished and state.succeeded


@pytest.mark.parametrize("error, expected", [
    ({"message": "bad file", "code": "invalid"}, "bad file"),
    ({"code": "invalid"}, "invalid"),
    ({"param": "x"}, '{"param": "x"}'),
    ("plain text", "plain text"),
    (None, None),
])
def test_parse_job_errors(error, expected):
    assert parse_job({"id": "j", "status": "failed", "error": error}).error == expected


def test_parse_job_ignores_wrongly_typed_optional_fields():
    state = parse_job({"id": "j", "status": "running", "model": 3, "fine_tuned_model": [], "trained_tokens": True})
    assert (state.model, state.fine_tuned_model, state.trained_tokens) == (None, None, None)
    assert not state.finished


@pytest.mark.parametrize("data", [None, [], "x", {}, {"id": "j"}, {"status": "running"}, {"id": 1, "status": "x"}])
def test_parse_job_rejects_other_shapes(data):
    with pytest.raises(JobError):
        parse_job(data)


# ---------- wait ----------

class Script:
    """A fake provider: each poll returns or raises the next item. Time only moves when we sleep."""

    def __init__(self, *items):
        self.items, self.polls, self.now, self.pauses = list(items), 0, 0.0, []

    def fetch(self, job_id):
        self.polls += 1
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, dict) else {"id": job_id, "status": item}

    def sleep(self, seconds):
        self.pauses.append(seconds)
        self.now += seconds

    def clock(self):
        return self.now

    def wait(self, **options):
        return wait("job-1", self.fetch, sleep=self.sleep, clock=self.clock, **options)


def test_wait_backs_off_and_starts_over_when_the_status_changes():
    script = Script("validating_files", "queued", "queued", "queued", "running", "running", "succeeded")
    seen = []
    state = script.wait(interval=10, max_interval=30, backoff=2, on_update=lambda s: seen.append(s.status))
    assert state.succeeded and script.polls == 7
    assert script.pauses == [10, 10, 20, 30, 10, 20]
    assert seen == ["validating_files", "queued", "running", "succeeded"]


def test_a_failed_or_cancelled_job_is_returned_not_raised():
    for status in ("failed", "cancelled"):
        state = Script("running", {"id": "job-1", "status": status, "error": {"message": "boom"}}).wait()
        assert state.status == status and state.finished and not state.succeeded
    assert state.error == "boom"


def test_a_status_it_has_never_seen_keeps_waiting():
    script = Script("pausing", "pausing", "succeeded")
    assert script.wait().succeeded and script.polls == 3


def test_transient_errors_are_retried_and_the_count_resets():
    hiccup = TransientError("HTTP 503")
    script = Script(hiccup, hiccup, "running", hiccup, hiccup, "succeeded")
    assert script.wait(max_errors=2).succeeded and script.polls == 6


def test_too_many_transient_errors_give_up():
    hiccup = TransientError("HTTP 503")
    script = Script(hiccup, hiccup, hiccup, "succeeded")
    with pytest.raises(JobError, match="gave up after 3 failed polls, the last: HTTP 503"):
        script.wait(max_errors=2)
    assert script.polls == 3


def test_a_permanent_error_stops_at_once():
    script = Script(JobError("HTTP 404"), "succeeded")
    with pytest.raises(JobError, match="404"):
        script.wait()
    assert script.polls == 1


def test_a_reply_for_another_job_is_refused():
    with pytest.raises(JobError, match="asked for job-1 but the reply is for job-2"):
        Script({"id": "job-2", "status": "running"}).wait()


def test_timeout_stops_waiting_and_clips_the_last_pause():
    script = Script(*["running"] * 50)
    with pytest.raises(JobError, match="stopped waiting after 100s with the job still running"):
        script.wait(interval=40, max_interval=40, timeout=100)
    assert script.pauses == [40, 40, 20] and script.now == 100


def test_timeout_when_no_poll_ever_worked():
    hiccup = TransientError("offline")
    with pytest.raises(JobError, match="still unknown"):
        Script(*[hiccup] * 10).wait(interval=10, timeout=25, max_errors=10)


def test_no_timeout_waits_as_long_as_it_takes():
    script = Script(*["running"] * 200, "succeeded")
    assert script.wait(interval=60, max_interval=60, timeout=None).succeeded
    assert script.now == 200 * 60


@pytest.mark.parametrize("options", [{"interval": 0}, {"interval": 5, "max_interval": 1}, {"backoff": 0.5},
                                     {"max_errors": -1}, {"timeout": 0}])
def test_wait_rejects_bad_settings(options):
    with pytest.raises(ValueError):
        Script("succeeded").wait(**options)


def test_format_state():
    state = JobState("j1", "succeeded", "base", "ft:base:me", 5000)
    assert format_state(state) == "j1: succeeded, base base, -> ft:base:me, 5,000 tokens trained"
    assert format_state(JobState("j2", "failed", error="bad file")) == "j2: failed, error: bad file"


# ---------- http_fetcher (urlopen is replaced, nothing leaves the machine) ----------

class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def patch_urlopen(monkeypatch, outcome):
    seen = {}

    def fake(request, timeout=None):
        seen.update(url=request.full_url, headers=dict(request.header_items()), method=request.get_method(),
                    timeout=timeout)
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(outcome)

    monkeypatch.setattr("urllib.request.urlopen", fake)
    return seen


def http_error(code, body=b'{"error": "x"}'):
    return urllib.error.HTTPError("http://x", code, "msg", {}, io.BytesIO(body))


def test_http_fetcher_builds_the_request_and_decodes_json(monkeypatch):
    seen = patch_urlopen(monkeypatch, b'{"id": "ftjob-1", "status": "queued"}')
    data = http_fetcher("https://api.example.com/v1/", "secret", timeout=7)("ftjob-1")
    assert data == {"id": "ftjob-1", "status": "queued"}
    assert seen["url"] == "https://api.example.com/v1/fine_tuning/jobs/ftjob-1"
    assert seen["method"] == "GET" and seen["timeout"] == 7
    assert seen["headers"]["Authorization"] == "Bearer secret"


def test_http_fetcher_without_a_key_sends_no_auth_and_quotes_the_id(monkeypatch):
    seen = patch_urlopen(monkeypatch, b"{}")
    http_fetcher("http://localhost:1234/v1")("a/b c")
    assert seen["url"].endswith("/fine_tuning/jobs/a%2Fb%20c")
    assert "Authorization" not in seen["headers"]


@pytest.mark.parametrize("code, kind", [(408, TransientError), (429, TransientError), (500, TransientError),
                                        (503, TransientError), (400, JobError), (401, JobError), (404, JobError)])
def test_http_fetcher_sorts_errors_into_retry_or_stop(monkeypatch, code, kind):
    patch_urlopen(monkeypatch, http_error(code))
    with pytest.raises(JobError) as caught:
        http_fetcher("https://api.example.com/v1", "secret")("j")
    assert type(caught.value) is kind
    assert f"HTTP {code}" in str(caught.value) and "secret" not in str(caught.value)


@pytest.mark.parametrize("outcome", [urllib.error.URLError("no route"), TimeoutError("slow"),
                                     ConnectionResetError("reset"), b"<html>not json</html>"])
def test_http_fetcher_treats_network_trouble_as_transient(monkeypatch, outcome):
    patch_urlopen(monkeypatch, outcome)
    with pytest.raises(TransientError):
        http_fetcher("https://api.example.com/v1")("j")


# ---------- command line ----------

def test_cli_check_exit_codes_and_cost(tmp_path, capsys):
    good, bad = tmp_path / "good.jsonl", tmp_path / "bad.jsonl"
    write_jsonl(good, [GOOD] * 3)
    write_jsonl(bad, [example(("user", "q"))])
    assert main(["check", str(good), "--min-examples", "3", "--epochs", "2", "--price-per-mtok", "5"]) == 0
    out = capsys.readouterr().out
    assert "3 examples, 3 usable" in out and "estimated training cost: $" in out and "2 epoch(s)" in out
    assert main(["check", str(bad), "--min-examples", "1"]) == 1
    assert "no assistant message" in capsys.readouterr().out


def test_cli_check_reports_a_missing_file(tmp_path, capsys):
    assert main(["check", str(tmp_path / "nope.jsonl")]) == 1
    assert capsys.readouterr().err.startswith("failed:")


def test_cli_wait_prints_each_status_and_the_model_name(capsys):
    script = Script("queued", "running", {"id": "job-1", "status": "succeeded", "fine_tuned_model": "ft:base:me"})
    assert main(["wait", "job-1", "--provider", "ollama"], fetch=script.fetch, sleep=script.sleep) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line.split(", ")[0] for line in out[:3]] == ["job-1: queued", "job-1: running", "job-1: succeeded"]
    assert out[-1] == "use this model: ft:base:me"


def test_cli_wait_exits_1_for_a_failed_job(capsys):
    script = Script({"id": "job-1", "status": "failed", "error": {"message": "bad file"}})
    assert main(["wait", "job-1"], fetch=script.fetch, sleep=script.sleep) == 1
    assert "error: bad file" in capsys.readouterr().out


def test_cli_wait_needs_a_key_from_the_environment(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["wait", "job-1"]) == 1
    assert "set OPENAI_API_KEY" in capsys.readouterr().err


def test_cli_wait_gives_up_cleanly(capsys):
    script = Script(*["running"] * 20)
    assert main(["wait", "job-1", "--interval", "10", "--timeout", "25"], fetch=script.fetch, sleep=script.sleep,
                clock=script.clock) == 1
    assert "stopped waiting" in capsys.readouterr().err
