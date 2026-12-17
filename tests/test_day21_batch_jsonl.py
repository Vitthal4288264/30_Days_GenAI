import json

import pytest

from genai30.batch import (CHAT_URL, build_requests, match, parse_line, retry_requests, split_batches, validate,
                           write_batches)
from genai30.batch.__main__ import main
from genai30.curation.pipeline import read_jsonl, write_jsonl


def requests_for(n=3, **kwargs):
    return build_requests([f"question {i}" for i in range(1, n + 1)], "test-model", **kwargs)


def ok_line(custom_id, text="hi", finish="stop", usage=(5, 2)):
    body = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}}
    return {"id": "batch_req", "custom_id": custom_id, "response": {"status_code": 200, "body": body}, "error": None}


def http_line(custom_id, status, message="nope"):
    body = {"error": {"message": message, "type": "some_error"}}
    return {"custom_id": custom_id, "response": {"status_code": status, "body": body}, "error": None}


def expired_line(custom_id):
    return {"custom_id": custom_id, "response": None,
            "error": {"code": "batch_expired", "message": "expired before it ran"}}


def size(request):
    return len((json.dumps(request, ensure_ascii=False) + "\n").encode())


def test_request_line_shape():
    assert build_requests(["Hello"], "test-model") == [{
        "custom_id": "req-000001", "method": "POST", "url": CHAT_URL,
        "body": {"model": "test-model", "messages": [{"role": "user", "content": "Hello"}]}}]


def test_system_prompt_comes_first_and_options_reach_the_body():
    body = requests_for(1, system="Be brief.", options={"max_completion_tokens": 50})[0]["body"]
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["max_completion_tokens"] == 50


@pytest.mark.parametrize("key", ["model", "messages"])
def test_options_cannot_replace_model_or_messages(key):
    with pytest.raises(ValueError, match="must not set"):
        requests_for(1, options={key: "x"})


def test_ids_come_from_the_record_or_its_position():
    built = build_requests([{"id": 7, "prompt": "a"}, {"prompt": "b"}], "test-model")
    assert [r["custom_id"] for r in built] == ["7", "req-000002"]


def test_custom_field_names():
    built = build_requests([{"key": "k1", "text": "a"}], "test-model", text_field="text", id_field="key")
    assert built[0]["custom_id"] == "k1"


@pytest.mark.parametrize("record", ["", "   ", {"prompt": 3}, {"other": "x"}])
def test_a_bad_prompt_names_the_record(record):
    with pytest.raises(ValueError, match="record 2"):
        build_requests(["fine", record], "test-model")


@pytest.mark.parametrize("model", [None, ""])
def test_a_model_is_required(model):
    with pytest.raises(ValueError, match="model"):
        build_requests(["a"], model)


def test_validate_rejects_no_requests():
    with pytest.raises(ValueError, match="no requests"):
        validate([])


@pytest.mark.parametrize("change, message", [
    ({"custom_id": "req-000001"}, "used twice"),
    ({"custom_id": 2}, "non-empty string"),
    ({"method": "GET"}, "method POST"),
    ({"url": "/v1/embeddings"}, "one endpoint"),
    ({"body": {"model": "other-model"}}, "one model"),
    ({"body": {}}, "no model"),
])
def test_validate_rejects(change, message):
    first, second = requests_for(2)
    with pytest.raises(ValueError, match=message):
        validate([first, {**second, **change}])


def test_split_by_request_count():
    parts = split_batches(requests_for(5), max_requests=2)
    assert [len(part) for part in parts] == [2, 2, 1]
    assert [r["custom_id"] for part in parts for r in part] == [r["custom_id"] for r in requests_for(5)]


def test_split_by_bytes_allows_an_exact_fit():
    built = requests_for(4)
    limit = size(built[0]) + size(built[1])
    assert [len(part) for part in split_batches(built, max_bytes=limit)] == [2, 2]
    assert [len(part) for part in split_batches(built, max_bytes=limit - 1)] == [1, 1, 1, 1]


def test_bytes_are_counted_not_characters(tmp_path):
    built = build_requests(["caf" + chr(0xE9) * 50] * 2, "test-model")
    assert size(built[0]) > len(json.dumps(built[0], ensure_ascii=False)) + 1
    paths = write_batches(tmp_path, built, max_bytes=size(built[0]))
    assert [path.stat().st_size for path in paths] == [size(built[0]), size(built[1])]


def test_one_request_over_the_byte_limit_is_an_error():
    with pytest.raises(ValueError, match="req-000001"):
        split_batches(requests_for(1), max_bytes=10)


@pytest.mark.parametrize("limits", [{"max_requests": 0}, {"max_bytes": 0}])
def test_limits_must_be_positive(limits):
    with pytest.raises(ValueError, match="positive"):
        split_batches(requests_for(1), **limits)


def test_written_files_read_back(tmp_path):
    built = requests_for(3)
    paths = write_batches(tmp_path / "out", built, max_requests=2)
    assert [path.name for path in paths] == ["part-001.jsonl", "part-002.jsonl"]
    assert [line for path in paths for line in read_jsonl(path)] == built


def test_leftover_parts_are_not_mixed_in(tmp_path):
    write_batches(tmp_path, requests_for(3), max_requests=1)
    with pytest.raises(ValueError, match="already holds"):
        write_batches(tmp_path, requests_for(1))


def test_a_bad_request_means_nothing_is_written(tmp_path):
    built = requests_for(3)
    built[2]["body"]["temperature"] = float("nan")
    with pytest.raises(ValueError):
        write_batches(tmp_path / "out", built, max_requests=1)
    assert not (tmp_path / "out").exists()


def test_parse_a_success():
    result = parse_line(ok_line("a", "Hello", usage=(11, 3)))
    assert (result.ok, result.text, result.finish_reason) == (True, "Hello", "stop")
    assert (result.prompt_tokens, result.completion_tokens) == (11, 3)
    assert not result.truncated and not result.retryable


def test_a_cut_off_answer_is_flagged():
    assert parse_line(ok_line("a", finish="length")).truncated


@pytest.mark.parametrize("status, retryable", [(400, False), (401, False), (404, False), (408, True),
                                               (429, True), (500, True), (503, True)])
def test_http_errors(status, retryable):
    result = parse_line(http_line("a", status, "broke"))
    assert (result.ok, result.error, result.status, result.retryable) == (False, "broke", status, retryable)


def test_an_expired_request_can_be_retried():
    result = parse_line(expired_line("a"))
    assert (result.code, result.status, result.retryable) == ("batch_expired", None, True)


def test_a_gateway_page_instead_of_json():
    line = {"custom_id": "a", "response": {"status_code": 502, "body": "<html>"}, "error": None}
    assert parse_line(line).error == "HTTP 502"


def test_an_empty_line_object_is_a_failure():
    assert parse_line({"custom_id": "a"}).error == "no response"


@pytest.mark.parametrize("message, code", [({"content": None, "refusal": "I will not"}, "refusal"),
                                           ({"content": None, "tool_calls": []}, "no_text")])
def test_an_answer_without_text_is_not_retried_and_still_costs_tokens(message, code):
    line = ok_line("a")
    line["response"]["body"]["choices"][0]["message"] = message
    result = parse_line(line)
    assert (result.ok, result.code, result.retryable, result.prompt_tokens) == (False, code, False, 5)


@pytest.mark.parametrize("line", [{}, {"custom_id": ""}, {"custom_id": 5}])
def test_a_line_without_custom_id_is_an_error(line):
    with pytest.raises(ValueError, match="custom_id"):
        parse_line(line)


def test_results_follow_the_request_order():
    built = requests_for(3)
    report = match(built, [ok_line(r["custom_id"], r["custom_id"]) for r in reversed(built)])
    assert [r.text for r in report.results] == ["req-000001", "req-000002", "req-000003"]
    assert report.missing == report.unknown == []


def test_missing_and_unknown_ids():
    report = match(requests_for(2), [ok_line("req-000002"), ok_line("stranger")])
    assert (report.missing, report.unknown) == (["req-000001"], ["stranger"])


def test_a_retry_replaces_a_failure():
    report = match(requests_for(1), [expired_line("req-000001"), ok_line("req-000001", "second time")])
    assert report.results[0].text == "second time"


def test_the_latest_failure_wins():
    report = match(requests_for(1), [expired_line("req-000001"), http_line("req-000001", 400)])
    assert report.results[0].status == 400


def test_a_later_failure_does_not_replace_an_answer():
    report = match(requests_for(1), [ok_line("req-000001", "kept"), expired_line("req-000001")])
    assert report.results[0].text == "kept"


def test_duplicate_request_ids_cannot_be_matched():
    with pytest.raises(ValueError, match="share a custom_id"):
        match(requests_for(1) * 2, [])


def test_retry_takes_missing_and_retryable_only():
    built = requests_for(5)
    report = match(built, [ok_line("req-000001"), http_line("req-000002", 400),
                           http_line("req-000003", 429), expired_line("req-000004")])
    assert [r["custom_id"] for r in retry_requests(built, report)] == ["req-000003", "req-000004", "req-000005"]


def test_report_counts_and_failure_list():
    report = match(requests_for(4), [ok_line("req-000001", finish="length"), http_line("req-000002", 400, "bad"),
                                     expired_line("req-000003")])
    text = report.format(show=1)
    assert [line.split()[-1] for line in text.splitlines()[:9]] == ["4", "1", "1", "2", "1", "1", "0", "5", "2"]
    assert "failed req-000002 (400): bad" in text
    assert "and 1 more failures" in text


@pytest.fixture
def prompts(tmp_path):
    path = tmp_path / "prompts.jsonl"
    write_jsonl(path, [{"id": "a", "prompt": "one"}, {"id": "b", "prompt": "two"}, {"id": "c", "prompt": "three"}])
    return path


def test_command_line_round_trip(tmp_path, prompts, capsys):
    parts = tmp_path / "parts"
    assert main(["build", str(prompts), "--out", str(parts), "--model", "test-model", "--max-requests", "2",
                 "--option", "max_tokens=20", "--option", "user=me"]) == 0
    files = sorted(str(p) for p in parts.glob("*.jsonl"))
    body = read_jsonl(files[0])[0]["body"]
    assert (len(files), body["max_tokens"], body["user"]) == (2, 20, "me")
    write_jsonl(tmp_path / "output.jsonl", [ok_line("a", "uno")])
    write_jsonl(tmp_path / "errors.jsonl", [expired_line("b")])
    answers, retry = tmp_path / "answers.jsonl", tmp_path / "retry"
    assert main(["parse", "--requests", *files, "--results", str(tmp_path / "output.jsonl"),
                 str(tmp_path / "errors.jsonl"), "--out", str(answers), "--retry", str(retry)]) == 0
    assert read_jsonl(answers) == [{"custom_id": "a", "text": "uno", "finish_reason": "stop"}]
    assert [r["custom_id"] for r in read_jsonl(retry / "part-001.jsonl")] == ["b", "c"]
    assert "2 request(s) to retry" in capsys.readouterr().out


def test_model_comes_from_the_environment(tmp_path, prompts, monkeypatch):
    monkeypatch.setenv("BATCH_MODEL", "env-model")
    assert main(["build", str(prompts), "--out", str(tmp_path / "p")]) == 0
    assert read_jsonl(tmp_path / "p" / "part-001.jsonl")[0]["body"]["model"] == "env-model"


def test_build_without_a_model_fails(tmp_path, prompts, monkeypatch, capsys):
    monkeypatch.delenv("BATCH_MODEL", raising=False)
    assert main(["build", str(prompts), "--out", str(tmp_path / "p")]) == 1
    assert "model" in capsys.readouterr().err


def test_parse_will_not_overwrite_an_input(tmp_path, capsys):
    write_jsonl(tmp_path / "req.jsonl", requests_for(1))
    write_jsonl(tmp_path / "out.jsonl", [ok_line("req-000001")])
    before = (tmp_path / "out.jsonl").read_bytes()
    assert main(["parse", "--requests", str(tmp_path / "req.jsonl"), "--results", str(tmp_path / "out.jsonl"),
                 "--out", str(tmp_path / "out.jsonl")]) == 1
    assert (tmp_path / "out.jsonl").read_bytes() == before
    assert "overwrite" in capsys.readouterr().err


def test_parse_of_a_file_that_is_not_a_request_file(tmp_path, capsys):
    write_jsonl(tmp_path / "wrong.jsonl", [{"prompt": "a"}])
    assert main(["parse", "--requests", str(tmp_path / "wrong.jsonl"),
                 "--results", str(tmp_path / "wrong.jsonl")]) == 1
    assert "custom_id" in capsys.readouterr().err
