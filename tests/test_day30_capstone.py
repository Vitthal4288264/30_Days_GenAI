import json
import math
import os
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import genai30
from genai30.agents import AgentLog, Candidate, EnsembleAgent, Opportunity, Estimate
from genai30.capstone import (
    FEED, HEADERS, MODES, AgentSession, NotifyError, SessionBusy, alert_text, build_app, catalogue, console_hook,
    demo_session, fan_out, file_hook, handle_forget, handle_run, hooks_from_env, stand_in_model, webhook_hook)
from genai30.llm import ChatClient
from genai30.pricing import synthetic_items
from genai30.tools.registry import fake_tool_transport, tool_call

A, B, C = "https://shop.example/a", "https://shop.example/b", "https://shop.example/c"
WORTH = {"bargain": 400.0, "fair": 205.0, "cheap": 100.0}  # what the one test estimator thinks each description is worth
LISTED = [
    Candidate("Big bargain", "bargain", 100.0, A),  # worth 400: $300 under
    Candidate("Small bargain", "fair", 120.0, B),  # worth 205: $85 under
    Candidate("Fair deal", "cheap", 95.0, C),  # worth 100: $5 under
]


def opportunity(title="Big bargain", listed=100.0, worth=400.0, url=A):
    return Opportunity(Candidate(title, "text", listed, url), Estimate(worth, {"table": worth}, {}))


def make(scan=None, hooks=None, **options):
    sent = []
    ensemble = EnsembleAgent({"table": lambda text: WORTH[text]}, log=AgentLog())
    session = AgentSession(scan or (lambda: LISTED), ensemble, hooks if hooks is not None else {"memory": sent.append}, **options)
    return session, sent


def model(*replies):
    transport = fake_tool_transport(*replies)
    return ChatClient("ollama", model="m", transport=transport), transport


def call(name, number, **arguments):
    return tool_call(name, arguments, f"{name}-{number}")


# ---- notification: the message ----------------------------------------------------------------------------------

def test_alert_text_says_what_it_costs_what_it_is_worth_and_where_to_look():
    assert alert_text(opportunity()) == "Big bargain is $100.00, worth about $400.00 ($300.00 less) https://shop.example/a"
    assert "$1,240.75" in alert_text(opportunity(worth=1240.75)) and "$1,140.75 less" in alert_text(opportunity(worth=1240.75))


def test_the_console_hook_writes_one_alert_line(capsys):
    console_hook()(opportunity())
    assert capsys.readouterr().out == "ALERT: " + alert_text(opportunity()) + "\n"


def test_the_console_hook_can_write_somewhere_else():
    lines = []
    console_hook(lines.append)(opportunity())
    assert lines == ["ALERT: " + alert_text(opportunity())]


# ---- notification: the file -------------------------------------------------------------------------------------

def test_the_file_hook_appends_one_json_line_per_alert(tmp_path):
    path = tmp_path / "alerts.jsonl"
    hook = file_hook(path, clock=lambda: 1_767_225_600.0)  # 2026-01-01 00:00:00 UTC
    hook(opportunity())
    hook(opportunity("Small bargain", 120.0, 205.0, B))
    first, second = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert first == {"at": "2026-01-01T00:00:00+00:00", "title": "Big bargain", "listed": 100.0, "estimate": 400.0, "discount": 300.0, "url": A}
    assert second["title"] == "Small bargain" and second["discount"] == 85.0


def test_the_file_hook_keeps_what_the_file_already_holds(tmp_path):
    path = tmp_path / "alerts.jsonl"
    path.write_text('{"old": true}\n', encoding="utf-8")
    file_hook(path)(opportunity())
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == '{"old": true}' and len(lines) == 2


def test_the_file_hook_keeps_text_readable_and_rounds_money(tmp_path):
    path = tmp_path / "a.jsonl"
    file_hook(path)(opportunity("Café table", 10.0, 20.123456, A))
    text = path.read_text(encoding="utf-8")
    assert "Café table" in text and json.loads(text)["estimate"] == 20.12


def test_the_file_hook_fails_loudly_when_it_cannot_write(tmp_path):
    with pytest.raises(OSError):
        file_hook(tmp_path / "missing-folder" / "alerts.jsonl")(opportunity())


# ---- notification: the webhook ----------------------------------------------------------------------------------

def test_the_webhook_posts_the_message_and_the_numbers_as_json():
    calls = []
    webhook_hook("https://hooks.example/abc", post=lambda url, body, timeout: calls.append((url, body, timeout)), timeout=3)(opportunity())
    [(url, body, timeout)] = calls
    assert url == "https://hooks.example/abc" and timeout == 3
    assert json.loads(body) == {"text": alert_text(opportunity()), "title": "Big bargain", "listed": 100.0,
                                "estimate": 400.0, "discount": 300.0, "url": A}


@pytest.mark.parametrize("url", ["", "hooks.example/abc", "ftp://hooks.example/x", "file:///etc/passwd", "file://localhost/etc/passwd", "https://", "javascript:alert(1)"])
def test_the_webhook_only_takes_http_and_https_urls_with_a_host(url):
    with pytest.raises(ValueError, match="http:// or https://"):
        webhook_hook(url)


@pytest.mark.parametrize("timeout", [0, -1, math.nan])
def test_the_webhook_needs_a_timeout_above_zero(timeout):
    with pytest.raises(ValueError, match="above 0"):
        webhook_hook("https://hooks.example/x", timeout=timeout)


def test_a_failing_webhook_names_the_host_and_never_the_secret_in_the_url():
    secret = "https://hooks.example/services/TOKEN-123456"

    def post(url, body, timeout):
        raise ConnectionError(f"could not reach {url}")  # a sender that puts the url in its own message

    with pytest.raises(NotifyError) as caught:
        webhook_hook(secret, post=post)(opportunity())
    text = str(caught.value)
    assert text == "webhook hooks.example failed: ConnectionError: could not reach [webhook url]"
    assert "TOKEN-123456" not in text
    assert caught.value.__cause__ is None and caught.value.__suppress_context__  # the chained error would print the url


@pytest.fixture
def receiver(monkeypatch):
    """A real HTTP server on this computer, so the standard-library sender is tried for real (no outside network)."""
    got, state = [], {"status": 200}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append((self.path, self.headers["Content-Type"], self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(state["status"])
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(urllib.request, "_opener", None)  # urlopen builds its opener, and reads the proxy settings, once
    yield f"http://127.0.0.1:{server.server_port}/hook/SECRET-TOKEN", got, state, server
    server.shutdown()
    server.server_close()


def test_the_real_sender_posts_json_to_a_server(receiver):
    url, got, _, _ = receiver
    webhook_hook(url)(opportunity())
    [(path, content_type, body)] = got
    assert path == "/hook/SECRET-TOKEN" and content_type == "application/json"
    assert json.loads(body)["text"] == alert_text(opportunity())


def test_the_real_sender_turns_an_error_status_into_a_notify_error_without_the_secret(receiver):
    url, got, state, _ = receiver
    state["status"] = 500
    with pytest.raises(NotifyError) as caught:
        webhook_hook(url)(opportunity())
    assert "127.0.0.1 failed: HTTPError" in str(caught.value) and "500" in str(caught.value)
    assert "SECRET-TOKEN" not in str(caught.value) and len(got) == 1


def test_the_real_sender_turns_a_refused_connection_into_a_notify_error(receiver):
    url, _, _, server = receiver
    server.shutdown()
    server.server_close()  # nothing listens on that port any more
    with pytest.raises(NotifyError, match="127.0.0.1 failed: URLError|127.0.0.1 failed: ConnectionRefusedError") as caught:
        webhook_hook(url, timeout=2)(opportunity())
    assert "SECRET-TOKEN" not in str(caught.value)


# ---- notification: several hooks --------------------------------------------------------------------------------

def test_fan_out_calls_every_hook_in_order_and_logs_each_delivery():
    order, log = [], AgentLog()
    fan_out({"one": lambda f: order.append("one"), "two": lambda f: order.append("two")}, log)(opportunity())
    assert order == ["one", "two"]
    assert [(e.agent, e.level, e.message, e.data) for e in log.entries] == [
        ("notify", "info", "sent by one", {"url": A}), ("notify", "info", "sent by two", {"url": A})]


def test_a_failing_hook_does_not_stop_the_others_or_the_alert():
    order, log = [], AgentLog()

    def broken(found):
        raise OSError("disk full")

    fan_out({"file": broken, "console": lambda f: order.append("console")}, log)(opportunity())  # no exception
    assert order == ["console"]
    [warning] = log.where(level="warning")
    assert warning.message == "file failed" and warning.data == {"url": A, "why": "OSError: disk full"}
    assert [e.message for e in log.where(level="info")] == ["sent by console"]


def test_when_every_hook_fails_fan_out_raises_and_names_each_reason():
    def failing(why):
        def hook(found):
            raise RuntimeError(why)
        return hook

    with pytest.raises(NotifyError, match="no notification got out") as caught:
        fan_out({"file": failing("a"), "webhook": failing("b")})(opportunity())
    assert "'file': 'RuntimeError: a'" in str(caught.value) and "'webhook': 'RuntimeError: b'" in str(caught.value)


def test_fan_out_needs_a_hook_and_ignores_later_changes_to_the_dict():
    with pytest.raises(ValueError, match="at least one hook"):
        fan_out({})
    hooks, order = {"a": lambda f: order.append("a")}, []
    hook = fan_out(hooks)
    hooks["b"] = lambda f: order.append("b")
    hook(opportunity())
    assert order == ["a"]


def test_fan_out_lets_keyboard_interrupt_through():
    def stop(found):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        fan_out({"x": stop})(opportunity())


def test_hooks_from_env_switches_on_only_what_is_set(tmp_path):
    assert hooks_from_env({}) == {}
    assert hooks_from_env({"GENAI30_ALERT_FILE": "", "GENAI30_ALERT_WEBHOOK": ""}) == {}
    assert list(hooks_from_env({"GENAI30_ALERT_FILE": str(tmp_path / "a.jsonl")})) == ["file"]
    assert list(hooks_from_env({"GENAI30_ALERT_WEBHOOK": "https://hooks.example/x"})) == ["webhook"]
    both = hooks_from_env({"GENAI30_ALERT_FILE": str(tmp_path / "a.jsonl"), "GENAI30_ALERT_WEBHOOK": "https://hooks.example/x"})
    assert list(both) == ["file", "webhook"]


def test_hooks_from_env_reads_the_real_environment_by_default(monkeypatch, tmp_path):
    monkeypatch.setenv("GENAI30_ALERT_FILE", str(tmp_path / "a.jsonl"))
    monkeypatch.delenv("GENAI30_ALERT_WEBHOOK", raising=False)
    assert list(hooks_from_env()) == ["file"]


def test_a_bad_webhook_url_in_the_environment_is_refused_without_printing_it():
    with pytest.raises(ValueError) as caught:
        hooks_from_env({"GENAI30_ALERT_WEBHOOK": "ftp://hooks.example/TOKEN-9"})
    assert "TOKEN-9" not in str(caught.value)


# ---- the session: a fixed run -----------------------------------------------------------------------------------

def test_a_fixed_run_prices_everything_and_alerts_about_the_biggest_discount():
    session, sent = make()
    report = session.run()
    assert report.mode == "fixed" and report.ok
    assert [o.candidate.title for o in sent] == ["Big bargain"]
    assert report.summary == "Scanned 3, new 3, priced 3, could not price 0. Alerted: Big bargain."
    assert report.rows == [["Big bargain", 100.0, 400.0, 300.0, 0.0, "alert sent"],
                           ["Small bargain", 120.0, 205.0, 85.0, 0.0, "beats the threshold, not alerted"],
                           ["Fair deal", 95.0, 100.0, 5.0, 0.0, "under the threshold"]]


def test_each_row_has_one_value_per_header():
    report = make()[0].run()
    assert HEADERS == ["Deal", "Listed $", "Worth $", "Discount $", "Estimators differ by $", "Result"]
    assert all(len(row) == len(HEADERS) for row in report.rows)


def test_the_alerts_list_says_which_hook_delivered_and_what_was_sent():
    report = make()[0].run()
    assert report.alerts == ["sent by memory", "sent: Big bargain, $300.00 under its estimate"]


def test_the_report_log_holds_only_the_lines_of_its_own_run():
    session, _ = make()
    first, second = session.run(), session.run()
    assert A in first.log and A not in second.log  # the first run's deal is not looked at again in the second
    assert "scanned" in first.log and "scanned" in second.log
    assert len(session.log.entries) == len(first.log.splitlines()) + len(second.log.splitlines())


def test_a_deal_is_alerted_once_and_the_next_run_takes_the_next_best():
    session, sent = make()
    session.run()
    second = session.run()
    assert [o.candidate.title for o in sent] == ["Big bargain", "Small bargain"]
    assert second.summary == "Scanned 3, new 2, priced 2, could not price 0. Alerted: Small bargain."
    assert [row[0] for row in second.rows] == ["Small bargain", "Fair deal"]
    third = session.run()
    assert len(sent) == 2 and third.summary == "Scanned 3, new 1, priced 1, could not price 0. No alert: no discount above $50.00."


def test_the_threshold_of_a_run_is_kept_for_the_next_runs():
    session, sent = make()
    report = session.run(threshold=500)
    assert session.agent.threshold == 500.0 and sent == []
    assert report.summary.endswith("No alert: no discount above $500.00.")
    assert {row[-1] for row in report.rows} == {"under the threshold"}
    session.run()  # no threshold given: 500 stays
    assert sent == []
    session.run(threshold=50)
    assert len(sent) == 1


def test_the_table_is_ordered_by_discount_whatever_the_order_of_the_feed():
    report = make(scan=lambda: [LISTED[2], LISTED[0], LISTED[1]])[0].run()
    assert [row[0] for row in report.rows] == ["Big bargain", "Small bargain", "Fair deal"]


def test_a_discount_exactly_at_the_threshold_does_not_beat_it():
    session, sent = make()
    report = session.run(threshold=85.0)  # the small bargain is exactly $85.00 under its estimate
    assert [o.candidate.title for o in sent] == ["Big bargain"]
    assert [row[5] for row in report.rows] == ["alert sent", "under the threshold", "under the threshold"]


def test_nothing_new_to_price_is_said_plainly():
    session, _ = make(scan=lambda: [])
    report = session.run()
    assert report.summary == "Scanned 0, new 0, priced 0, could not price 0. No alert: nothing new to price."
    assert report.rows == [] and report.alerts == []


@pytest.mark.parametrize("bad", [-1, math.nan, math.inf, True, "50", [50]])
def test_a_bad_threshold_is_refused_before_anything_runs(bad):
    scans = []
    session, sent = make(scan=lambda: scans.append(1) or LISTED)
    with pytest.raises(ValueError, match="threshold"):
        session.run(threshold=bad)
    assert scans == [] and sent == [] and session.agent.threshold == 50.0


def test_a_zero_threshold_is_allowed():
    session, sent = make()
    session.run(threshold=0)
    assert len(sent) == 1 and session.agent.threshold == 0.0


def test_a_bad_mode_is_refused_and_model_mode_needs_a_client():
    session, _ = make()
    assert MODES == ("fixed", "model")
    with pytest.raises(ValueError, match="mode must be one of"):
        session.run("magic")
    with pytest.raises(ValueError, match="needs a chat client"):
        session.run("model")
    assert session.log.entries == []


def test_a_listing_that_cannot_be_priced_gets_a_row_of_its_own():
    odd = Candidate("Odd thing", "unknown words", 10.0, "https://shop.example/odd")
    report = make(scan=lambda: [*LISTED, odd])[0].run()
    assert report.summary.startswith("Scanned 4, new 4, priced 3, could not price 1.")
    assert report.rows[-1][:5] == ["Odd thing", 10.0, "", "", ""]
    assert report.rows[-1][5].startswith("could not price: 0 of 1 estimators answered, 1 needed")


def test_a_long_reason_is_cut_in_the_table_but_not_in_the_log():
    odd = Candidate("Odd thing", "x" * 300, 10.0, "https://shop.example/odd")
    def long_complaint(text):
        raise ValueError("y" * 300)

    ensemble = EnsembleAgent({"table": long_complaint}, log=AgentLog())
    report = AgentSession(lambda: [odd], ensemble, {"m": lambda f: None}).run()
    assert len(report.rows[0][5]) == len("could not price: ") + 100
    assert "y" * 300 in report.log


# ---- the session: when things go wrong --------------------------------------------------------------------------

def test_a_failing_scan_becomes_a_report_not_an_exception():
    def scan():
        raise ValueError("the feed is broken")

    session, sent = make(scan=scan)
    report = session.run()
    assert not report.ok and report.summary == "Run failed: ValueError: the feed is broken"
    assert report.rows == [] and sent == []
    assert "session" in report.log and "run failed" in report.log
    assert session.run().summary == report.summary  # a second run is not refused as busy: the lock was released


def test_when_no_hook_delivers_the_run_fails_and_the_deal_is_tried_again_next_time():
    mood = {"up": False}

    def flaky(found):
        if not mood["up"]:
            raise OSError("network down")

    session, _ = make(hooks={"flaky": flaky})
    failed = session.run()
    assert not failed.ok and failed.summary.startswith("Run failed: NotifyError: no notification got out")
    assert failed.rows[0][5].startswith("alert NOT delivered: NotifyError")
    assert any(line.startswith("not delivered: Big bargain") for line in failed.alerts)
    assert A not in session.agent.seen
    mood["up"] = True
    again = session.run()
    assert again.ok and again.rows[0][:1] == ["Big bargain"] and again.rows[0][5] == "alert sent"


def test_one_failing_hook_among_working_ones_is_a_warning_not_a_failure():
    def broken(found):
        raise OSError("disk full")

    sent = []
    session, _ = make(hooks={"file": broken, "memory": sent.append})
    report = session.run()
    assert report.ok and len(sent) == 1 and report.rows[0][5] == "alert sent"
    assert "file failed: OSError: disk full" in report.alerts and "sent by memory" in report.alerts


def test_the_seen_file_is_read_at_the_start_and_written_after_every_run(tmp_path):
    seen = tmp_path / "seen.json"
    seen.write_text(json.dumps([A]))
    session, sent = make(seen_path=seen)
    report = session.run()
    assert report.summary.startswith("Scanned 3, new 2") and [o.candidate.title for o in sent] == ["Small bargain"]
    assert json.loads(seen.read_text()) == [A, B]
    assert "2 deal(s) already alerted" in session.info()


def test_an_unwritable_seen_file_is_reported_not_hidden(tmp_path):
    session, sent = make(seen_path=tmp_path / "no-such-folder" / "seen.json")
    report = session.run()
    assert len(sent) == 1 and not report.ok
    assert "could not save seen.json" in report.summary and "could not save the seen file" in report.log


def test_forget_clears_the_memory_and_its_file_so_a_deal_can_be_alerted_again(tmp_path):
    seen = tmp_path / "seen.json"
    session, sent = make(seen_path=seen)
    session.run()
    assert json.loads(seen.read_text()) == [A]
    assert session.forget() == 1
    assert json.loads(seen.read_text()) == [] and session.agent.seen == set()
    session.run()
    assert [o.candidate.title for o in sent] == ["Big bargain", "Big bargain"]
    assert any(e.message == "forgot past alerts" and e.data == {"count": 1} for e in session.log.entries)
    assert make()[0].forget() == 0


def test_info_lists_the_weights_the_hooks_and_the_alert_limit():
    session, _ = make(hooks={"console": print, "file": print})
    assert session.info() == "Estimators: table 1.00. Alerts go to: console, file. At most 1 alert per run; 0 deal(s) already alerted."


def test_a_second_run_or_a_forget_while_a_run_is_going_is_refused():
    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        assert release.wait(10)
        return LISTED

    session, _ = make(scan=slow)
    done = []
    worker = threading.Thread(target=lambda: done.append(session.run()))
    worker.start()
    assert started.wait(10)
    with pytest.raises(SessionBusy, match="already in progress"):
        session.run()
    with pytest.raises(SessionBusy):
        session.forget()
    release.set()
    worker.join(10)
    assert done[0].ok and session.run().ok  # the lock is free again


# ---- the session: the model decides -----------------------------------------------------------------------------

def test_a_model_run_shows_alerts_and_refusals_in_the_same_table():
    client, _ = model([call("scan_for_deals", 1)],
                      [call("estimate_price", 2, url=A), call("estimate_price", 3, url=C)],
                      [call("send_alert", 4, url=C)],  # $5 under: refused
                      [call("send_alert", 5, url=A)],
                      "I alerted you about the big bargain.")
    session, sent = make(client=client)
    report = session.run("model")
    assert report.mode == "model" and report.ok and report.summary == "I alerted you about the big bargain."
    assert [o.candidate.title for o in sent] == ["Big bargain"]
    assert report.rows == [["Big bargain", 100.0, 400.0, 300.0, 0.0, "alert sent"],
                           ["Fair deal", 95.0, 100.0, 5.0, 0.0, "alert refused: discount $5.00 does not beat the threshold $50.00"]]
    assert "refused: Fair deal: discount $5.00 does not beat the threshold $50.00" in report.alerts
    assert "sent: Big bargain, $300.00 under its estimate" in report.alerts


def test_a_deal_that_was_sent_stays_sent_when_a_repeat_request_is_refused():
    client, _ = model([call("scan_for_deals", 1)], [call("estimate_price", 2, url=A)],
                      [call("send_alert", 3, url=A), call("send_alert", 4, url=A)], "done")
    session, sent = make(client=client)
    report = session.run("model")
    assert len(sent) == 1 and report.rows[0][5] == "alert sent"  # the second call was refused as "already alerted"
    assert any(line.startswith("refused: Big bargain: https://shop.example/a was already alerted") for line in report.alerts)


def test_a_deal_refused_before_it_was_priced_shows_as_sent_once_it_is_priced_and_sent():
    client, _ = model([call("scan_for_deals", 1)], [call("send_alert", 2, url=A)], [call("estimate_price", 3, url=A)],
                      [call("send_alert", 4, url=A)], "done")
    session, sent = make(client=client)
    report = session.run("model")
    assert len(sent) == 1 and report.rows == [["Big bargain", 100.0, 400.0, 300.0, 0.0, "alert sent"]]
    assert "has not been priced" in report.alerts[0]


def test_a_failing_model_makes_a_failed_report_but_the_alert_already_sent_is_remembered(tmp_path):
    client, _ = model([call("scan_for_deals", 1)], [call("estimate_price", 2, url=A)], [call("send_alert", 3, url=A)])
    seen = tmp_path / "seen.json"
    session, sent = make(client=client, seen_path=seen)
    report = session.run("model")
    assert not report.ok and report.summary.startswith("Run failed: LLMError")
    assert len(sent) == 1 and json.loads(seen.read_text()) == [A]
    assert report.rows[0][5] == "alert sent"


def test_an_empty_model_summary_gets_a_placeholder():
    client, _ = model([call("scan_for_deals", 1)], "")
    assert make(client=client)[0].run("model").summary == "(the model gave no summary)"


def test_the_threshold_given_to_a_model_run_reaches_the_prompt_the_model_sees():
    client, transport = model("nothing to do")
    session, _ = make(client=client)
    session.run("model", threshold=75)
    assert "more than $75.00" in transport.seen[0]["messages"][0]["content"]


# ---- the offline demo -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, price", [("premium waterproof headphones", 162.0), ("budget phone black", 247.5), ("laptop", 700.0),
                                         ("standard monitor", 250.0), ("premium laptop", 1260.0)])
def test_the_catalogue_prices_by_product_and_tier_on_whole_words(text, price):
    assert catalogue(text) == pytest.approx(price)  # "phone" must not match inside "headphones"


def test_the_catalogue_refuses_a_product_it_does_not_know():
    with pytest.raises(ValueError, match="no known product"):
        catalogue("mystery gadget silver")


def test_the_demo_alerts_the_biggest_discount_first_then_the_next_one_then_nothing(capsys):
    session = demo_session()
    first, second, third = session.run(), session.run(), session.run()
    assert first.rows[0][0] == "Premium wireless laptop" and first.rows[0][5] == "alert sent"
    assert second.rows[0][0] == "Budget phone" and second.rows[0][5] == "alert sent"
    assert third.alerts == [] and third.summary.endswith("No alert: no discount above $50.00.")
    out = capsys.readouterr().out
    assert out.count("ALERT:") == 2 and out.index("laptop") < out.index("phone")


def test_the_demo_cannot_price_a_product_nobody_knows():
    report = demo_session().run()
    assert report.summary.startswith("Scanned 5, new 5, priced 4, could not price 1.")
    assert report.rows[-1][0] == "Mystery gadget" and report.rows[-1][5].startswith("could not price: 2 of 3 estimators answered, 3 needed")


def test_the_demo_weights_add_up_to_one_and_favour_the_estimator_that_knows_the_catalogue():
    weights = demo_session().agent.ensemble.weights
    assert sum(weights.values()) == pytest.approx(1.0) and set(weights) == {"median", "ridge", "catalogue"}
    assert weights["catalogue"] == max(weights.values())


def test_the_demo_is_the_same_every_time_for_the_same_seed():
    assert demo_session(seed=3).run().rows == demo_session(seed=3).run().rows


def test_the_demo_stand_in_model_asks_for_an_alert_and_the_planner_decides():
    session = demo_session()
    refused = session.run("model", threshold=500)
    assert refused.ok and "The planner refused it" in refused.summary and "does not beat the threshold $500.00" in refused.summary
    assert not any(row[5] == "alert sent" for row in refused.rows) and not any(line.startswith("sent:") for line in refused.alerts)
    sent = session.run("model", threshold=50)
    assert "alert sent for Premium wireless laptop" in sent.summary and sent.rows[0][5] == "alert sent"


def test_the_stand_in_model_scans_prices_every_listing_asks_for_one_alert_and_then_summarises():
    session = demo_session()
    session.run("model")
    [finished] = [e for e in session.log.entries if e.message == "model finished"]
    assert finished.data["tools"] == ["scan_for_deals"] + ["estimate_price"] * 5 + ["send_alert"]
    assert finished.data["rounds"] == 4


def test_the_stand_in_model_says_so_when_there_is_nothing_new():
    client = ChatClient("ollama", model="stand-in", transport=stand_in_model())
    session, _ = make(scan=lambda: [], client=client)
    assert session.run("model").summary == "The scan found nothing new."


def test_the_stand_in_model_reports_a_failed_scan():
    def scan():
        raise ValueError("feed down")

    client = ChatClient("ollama", model="stand-in", transport=stand_in_model())
    report = make(scan=scan, client=client)[0].run("model")
    assert report.ok and report.summary.startswith("The scan failed: ") and "feed down" in report.summary


def test_the_stand_in_model_says_so_when_nothing_could_be_priced():
    client = ChatClient("ollama", model="stand-in", transport=stand_in_model())
    ensemble = EnsembleAgent({"table": lambda text: 1 / 0}, log=AgentLog())
    session = AgentSession(lambda: LISTED, ensemble, {"m": lambda f: None}, client)
    assert session.run("model").summary == "I could not price any of the listings."


def test_the_demo_feed_has_five_listings_with_distinct_urls():
    assert len(FEED) == 5 and len({c.url for c in FEED}) == 5


def test_the_demo_can_keep_its_memory_in_a_file(tmp_path):
    seen = tmp_path / "seen.json"
    demo_session(seen_path=str(seen)).run()
    assert json.loads(seen.read_text()) == ["https://shop.example/laptop"]
    assert demo_session(seen_path=str(seen)).run().rows[0][0] == "Budget phone"  # a new session, the same memory


def test_the_demo_threshold_can_be_chosen():
    assert demo_session(threshold=400.0).run().alerts == []


# ---- the page (no Gradio needed) ---------------------------------------------------------------------------------

def test_the_run_button_returns_the_four_things_the_page_shows():
    session, _ = make()
    summary, rows, alerts, log = handle_run(session, "fixed", 50.0)
    assert summary.endswith("Alerted: Big bargain.") and len(rows) == 3
    assert alerts.splitlines() == ["sent by memory", "sent: Big bargain, $300.00 under its estimate"] and "scanned" in log


def test_a_run_with_no_alert_says_so():
    session, _ = make()
    assert handle_run(session, "fixed", 900.0)[2] == "no alert this run"


def test_bad_input_and_a_busy_session_become_text_on_the_page():
    session, _ = make()
    assert handle_run(session, "fixed", -5) == ("[error] the threshold must be a number, 0 or more", [], "", "")
    assert handle_run(session, "model", 50)[0] == "[error] model mode needs a chat client"
    session._lock.acquire()
    try:
        assert handle_run(session, "fixed", 50)[0] == "[error] a run is already in progress"
        assert handle_forget(session) == "[error] a run is already in progress"
    finally:
        session._lock.release()


def test_the_forget_button_says_how_many_it_forgot(tmp_path):
    session, _ = make()
    session.run()
    assert handle_forget(session) == "Forgot 1 alerted deal(s); they can be alerted again."
    assert handle_forget(session) == "Forgot 0 alerted deal(s); they can be alerted again."


def test_the_forget_button_shows_a_file_error_as_text_and_forgets_nothing(tmp_path):
    session, _ = make(seen_path=tmp_path / "gone" / "seen.json")
    session.run()  # alerts about A, but the seen file cannot be saved
    assert handle_forget(session).startswith("[error] ") and session.agent.seen == {A}


def test_build_app_explains_a_missing_gradio(monkeypatch):
    monkeypatch.setitem(sys.modules, "gradio", None)  # makes "import gradio" raise ImportError
    with pytest.raises(ImportError, match=r"pip install -e \.\[ui\]"):
        build_app(make()[0])


def test_build_app_makes_a_page_with_the_controls_and_headers():
    gr = pytest.importorskip("gradio")
    session, _ = make()
    app = build_app(session, title="Test page")
    assert isinstance(app, gr.Blocks) and app.title == "Test page"
    blocks = list(app.blocks.values())
    [radio] = [b for b in blocks if isinstance(b, gr.Radio)]
    [slider] = [b for b in blocks if isinstance(b, gr.Slider)]
    [table] = [b for b in blocks if isinstance(b, gr.Dataframe)]
    assert [value for _, value in radio.choices] == ["fixed"]  # no chat client, so no model mode
    assert slider.value == 50.0 and slider.maximum == 500
    assert list(table.headers) == HEADERS
    assert {b.value for b in blocks if isinstance(b, gr.Button)} == {"Run the agents", "Forget past alerts"}


def test_the_model_choice_appears_only_with_a_client_and_the_slider_grows_with_a_big_threshold():
    gr = pytest.importorskip("gradio")
    client, _ = model("x")
    app = build_app(make(client=client, threshold=800.0)[0])
    [radio] = [b for b in app.blocks.values() if isinstance(b, gr.Radio)]
    [slider] = [b for b in app.blocks.values() if isinstance(b, gr.Slider)]
    assert [value for _, value in radio.choices] == ["fixed", "model"]
    assert slider.value == 800.0 and slider.maximum == 1600.0


def test_the_page_runs_the_agents_through_gradios_own_api(monkeypatch):
    pytest.importorskip("gradio")
    gradio_client = pytest.importorskip("gradio_client")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    session = demo_session({"memory": lambda found: None})
    app = build_app(session)
    app.launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True)
    try:
        client = gradio_client.Client(app.local_url, verbose=False)
        summary, table, alerts, log = client.predict("fixed", 50, api_name="/run")
        rows = table["data"] if isinstance(table, dict) else table
        assert summary.endswith("Alerted: Premium wireless laptop.") and rows[0][0] == "Premium wireless laptop"
        assert "sent by memory" in alerts and "scanned" in log
        assert client.predict(api_name="/forget") == "Forgot 1 alerted deal(s); they can be alerted again."
    finally:
        app.close()


# ---- the command line --------------------------------------------------------------------------------------------

def run_python(code, *, hide=()):
    source = str(Path(genai30.__file__).resolve().parent.parent)
    prefix = "".join(f"import sys; sys.modules[{name!r}] = None\n" for name in hide)
    return subprocess.run([sys.executable, "-c", prefix + code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": source})


@pytest.fixture
def cli(monkeypatch):
    """The command with the page replaced by the session itself, and a launcher that only takes note."""
    import genai30.capstone.__main__ as module

    monkeypatch.setattr(module, "build_app", lambda session: session)
    for name in ("GENAI30_ALERT_FILE", "GENAI30_ALERT_WEBHOOK"):
        monkeypatch.delenv(name, raising=False)
    launched = []

    def run(*argv, **options):
        code = module.main(list(argv), launch=lambda app, port: launched.append((app, port)), **options)
        return code, launched

    return run


def test_the_command_without_files_starts_the_offline_demo(cli, capsys):
    code, launched = cli()
    assert code == 0 and capsys.readouterr().out.startswith("Estimators: median ")
    [(session, port)] = launched
    assert isinstance(session, AgentSession) and port == 7860 and session.hook_names == ["console"]


def test_the_options_reach_the_session(cli, tmp_path, capsys):
    alerts, seen = tmp_path / "alerts.jsonl", tmp_path / "seen.json"
    code, launched = cli("--port", "9001", "--threshold", "100", "--alert-file", str(alerts), "--seen", str(seen))
    session = launched[0][0]
    assert code == 0 and launched[0][1] == 9001 and session.agent.threshold == 100.0 and session.hook_names == ["console", "file"]
    session.run()
    assert json.loads(alerts.read_text().splitlines()[0])["title"] == "Premium wireless laptop"
    assert json.loads(seen.read_text()) == ["https://shop.example/laptop"] and "ALERT:" in capsys.readouterr().out


def test_the_environment_switches_on_the_file_and_the_webhook_and_the_option_wins_over_it(cli, monkeypatch, tmp_path):
    monkeypatch.setenv("GENAI30_ALERT_FILE", str(tmp_path / "from-env.jsonl"))
    monkeypatch.setenv("GENAI30_ALERT_WEBHOOK", "https://hooks.example/x")
    session = cli()[1][0][0]
    assert session.hook_names == ["console", "file", "webhook"]
    monkeypatch.delenv("GENAI30_ALERT_WEBHOOK")  # the run below must not try to reach a real address
    session = cli("--alert-file", str(tmp_path / "from-option.jsonl"))[1][1][0]
    session.run()
    assert (tmp_path / "from-option.jsonl").exists() and not (tmp_path / "from-env.jsonl").exists()


def test_a_bad_webhook_url_stops_the_command_without_printing_it(cli, monkeypatch, capsys):
    monkeypatch.setenv("GENAI30_ALERT_WEBHOOK", "ftp://hooks.example/TOKEN-77")
    code, launched = cli()
    err = capsys.readouterr().err
    assert code == 1 and launched == [] and err.startswith("failed: ") and "TOKEN-77" not in err


def test_a_feed_without_prices_or_prices_without_a_feed_is_a_usage_error(cli, capsys):
    with pytest.raises(SystemExit) as caught:
        cli("feed.json")
    assert caught.value.code == 2 and "both feed.json and prices.jsonl" in capsys.readouterr().err


def test_the_page_is_launched_on_this_computer_only():
    import genai30.capstone.__main__ as module

    class App:
        def launch(self, **options):
            self.options = options

    app = App()
    module._launch(app, 7861)
    assert app.options == {"server_name": "127.0.0.1", "server_port": 7861}  # not 0.0.0.0: the page has no password


def test_without_gradio_the_command_says_how_to_get_it(monkeypatch, capsys):
    import genai30.capstone.__main__ as module

    monkeypatch.setitem(sys.modules, "gradio", None)
    code = module.main([], launch=lambda app, port: pytest.fail("must not launch"))
    assert code == 1 and "pip install -e .[ui,structured]" in capsys.readouterr().err


def test_the_help_text_works(capsys):
    source = str(Path(genai30.__file__).resolve().parent.parent)
    done = subprocess.run([sys.executable, "-m", "genai30.capstone", "--help"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": source})
    assert done.returncode == 0 and "deal-hunting agents in a web page" in done.stdout and "--alert-file" in done.stdout


LISTINGS = [
    ("Aurora 27-inch monitor", "premium monitor wireless new", "https://deals.example.com/p/1"),
    ("Tessel keyboard", "budget keyboard black", "https://deals.example.com/p/2"),
]


@pytest.fixture
def files(tmp_path):
    feed, prices = tmp_path / "feed.json", tmp_path / "prices.jsonl"
    feed.write_text(json.dumps([{"title": t, "description": d, "url": u} for t, d, u in LISTINGS]))
    prices.write_text("\n".join(json.dumps({"text": i["text"], "price": i["price"]}) for i in synthetic_items(60, seed=5)) + "\n")
    return feed, prices


def test_your_own_feed_and_prices_are_scanned_priced_and_alerted(cli, files, capsys):
    pytest.importorskip("pydantic")
    from genai30.deals.structured import ScriptedTransport

    deal = {"deals": [{"title": LISTINGS[0][0], "summary": "A fair price today.", "price": "$300.00", "url": LISTINGS[0][2]}]}
    feed, prices = files
    code, launched = cli(str(feed), str(prices), "--model", "m", transport=ScriptedTransport([json.dumps(deal)]))
    session = launched[0][0]
    assert code == 0 and capsys.readouterr().out.startswith("Estimators: median ") and session.hook_names == ["console"]
    weights = session.agent.ensemble.weights
    assert sum(weights.values()) == pytest.approx(1.0) and weights != {"median": 1.0, "ridge": 1.0}  # fitted, not left equal
    report = session.run()
    assert report.ok and report.summary.endswith("Alerted: Aurora 27-inch monitor.") and report.rows[0][1] == 300.0
    assert "ALERT: Aurora 27-inch monitor is $300.00" in capsys.readouterr().out


def test_the_limit_option_reaches_the_scanner(cli, files):
    pytest.importorskip("pydantic")
    from genai30.deals.structured import ScriptedTransport

    def deals(*numbers):
        return json.dumps({"deals": [{"title": LISTINGS[n][0], "summary": "A fair price today.", "price": "$300.00", "url": LISTINGS[n][2]} for n in numbers]})

    feed, prices = files
    transport = ScriptedTransport([deals(0, 1), deals(0)])  # two deals break a limit of 1; the retry has one
    session = cli(str(feed), str(prices), "--limit", "1", transport=transport)[1][0][0]
    assert session.run().summary.startswith("Scanned 1, new 1")


def test_llm_estimate_adds_the_chat_model_as_an_estimator(cli, files, tmp_path):
    pytest.importorskip("pydantic")
    from genai30.llm import fake_transport

    feed, prices = files
    seen = tmp_path / "seen.json"
    seen.write_text(json.dumps([LISTINGS[0][2]]))
    session = cli(str(feed), str(prices), "--llm-estimate", "--threshold", "75", "--seen", str(seen),
                  transport=fake_transport("$100.00"))[1][0][0]
    assert list(session.agent.ensemble.estimators) == ["median", "ridge", "model"]
    assert "model " in session.info()
    assert session.agent.threshold == 75.0 and "1 deal(s) already alerted" in session.info()


def test_too_few_prices_stops_the_command_with_a_reason(cli, files, capsys):
    pytest.importorskip("pydantic")
    feed, prices = files
    prices.write_text("\n".join(prices.read_text().splitlines()[:5]) + "\n")
    code, launched = cli(str(feed), str(prices))
    assert code == 1 and launched == [] and "at least 10 are needed" in capsys.readouterr().err


def test_without_pydantic_a_real_feed_says_how_to_get_it(files):
    feed, prices = files
    done = run_python(f"from genai30.capstone.__main__ import main; raise SystemExit(main({[str(feed), str(prices)]!r}))", hide=("pydantic",))
    assert done.returncode == 1 and "pip install -e .[ui,structured]" in done.stderr


def test_importing_the_package_needs_neither_gradio_nor_pydantic():
    probe = run_python("import sys, genai30.capstone; print('gradio' in sys.modules, 'pydantic' in sys.modules)")
    assert probe.stdout.strip() == "False False", probe.stderr
    blocked = run_python("import genai30.capstone, genai30.capstone.__main__; print('ok')", hide=("pydantic", "gradio"))
    assert blocked.stdout.strip() == "ok", blocked.stderr
