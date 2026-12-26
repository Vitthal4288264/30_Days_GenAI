# Day 30: Capstone: the agents in a Gradio page, with a notification hook

**Course link:** Week 8, Day 5 (the agentic platform wrap-up). A self-contained snapshot lives in [`Day-30/`](../../Day-30/README.md).

## What I built

`src/genai30/capstone/`. No new dependency: the page needs Gradio (`pip install -e .[ui]`), a real feed needs pydantic for the Day 28 scanner (`.[structured]`), and importing the package needs neither.

- **`notify.py`: the notification hook.** A hook is `hook(opportunity)` that raises when nothing got out; it plugs into `PlanningAgent(notify=...)`. `console_hook()`, `file_hook(path)` (one JSON line per alert, to follow with `tail -f`) and `webhook_hook(url)` (POSTs `{"text", "title", "listed", "estimate", "discount", "url"}` as JSON with the standard library, `text` being the one-line message). `fan_out(hooks, log)` sends through all of them: a hook that fails is logged as a warning and the others still run; only when every hook fails does it raise `NotifyError`, so the planner does not mark the deal as seen and tries again next run. `hooks_from_env()` switches on a file (`GENAI30_ALERT_FILE`) and a webhook (`GENAI30_ALERT_WEBHOOK`). A webhook url often holds a secret token, so it is checked at construction (http or https, with a host), taken from an environment variable instead of a command-line flag, and never appears in an error or the log: failures name the host only.
- **`session.py`: `AgentSession`.** It owns the planner, the ensemble and the log, and `run(mode, threshold)` is all a button needs. `mode="fixed"` runs the planner's scan, price, alert; `mode="model"` lets a chat model call the same steps as tools. It returns a `RunReport` (`ok`, a one-line `summary`, `rows` for a table, `alerts`, and this run's `log` lines). A failure inside a run (a broken feed, a model error, no hook delivering) becomes a report with `ok=False`, not an exception; a bad argument raises `ValueError`. A lock makes a second `run()` or `forget()` during a run raise `SessionBusy`. `forget()` clears the "already alerted" memory and its file. The table and the alert lines are read back from the shared Day 29 log, so both modes show the same way.
- **`app.py`: the page.** `build_app(session)` makes a `gr.Blocks` page: a mode choice (the model option only when the session has a client), a threshold slider, "Run the agents" and "Forget past alerts" buttons, and boxes for what happened, the priced deals, the alerts and this run's log. Gradio is imported inside `build_app`; the two button handlers (`handle_run`, `handle_forget`) are plain functions that turn every refusal into text on the page.
- **`offline.py`: a session that needs nothing.** Five made-up listings, three estimators (the Day 22 median and ridge baselines plus a catalogue rule) with weights fitted on 100 held-back products, and a rule-based **stand-in model** that follows the tool loop: scan, price everything, ask for an alert about the biggest discount, summarise. It asks whatever the threshold is, so you can watch the planner's rules refuse it. It is not a language model.
- **`__main__.py`:** `python -m genai30.capstone` opens the offline demo; `python -m genai30.capstone feed.json prices.jsonl --provider ollama --seen seen.json --alert-file alerts.jsonl` uses your own feed and prices (the same files as Day 29). The page listens on `127.0.0.1` only and has no password, and there is deliberately no `--share`.

## Try it

```bash
pip install -e .[dev,ui,structured]
pytest tests/test_day30_capstone.py            # 104 tests, all offline: 97 run without Gradio or pydantic, 7 skip themselves there
python days/day30_capstone/demo.py             # the session without the page: three alert hooks, a refusal, a dead webhook
python -m genai30.capstone                     # the page, on http://127.0.0.1:7860, with the offline demo data
```

On the page: click **Run the agents** three times. The first alerts the laptop (about $350 under its estimate), the second the phone ($56 under), the third nothing. Then move the slider to 500, choose "model", and click: the stand-in model asks for an alert and the planner refuses it, with the reason in the table. "Forget past alerts" starts again.

From the demo (made-up products):

```
-- click 1
Scanned 5, new 5, priced 4, could not price 1. Alerted: Premium wireless laptop.
   Premium wireless laptop          890.00 1,240.75   350.75  alert sent
   Budget phone                     180.00   236.55    56.55  beats the threshold, not alerted
   ...
-- model mode, threshold $500: refused
   Premium wireless laptop          890.00 1,240.75   350.75  alert refused: discount $350.75 does not beat the threshold $500.00
```

## What I learned

- **A page makes the agents' hidden state matter.** `PlanningAgent` keeps what it scanned and priced between its steps, and a button can be clicked twice. A lock taken without waiting turns the second click into "a run is already in progress" instead of two runs fighting over that state (or two bills for model calls). A test holds one run inside the scan with a thread event and checks that `run()` and `forget()` are both refused and that the lock is free again afterwards.
- **Read the table back from the log, not from the return value.** `PlanningAgent.run()` returns a `Plan`, but the model mode returns only the model's last sentence, and a run that fails after pricing returns nothing. The planner already logs every price, alert, refusal and delivery failure with the url, so one function turns those lines into rows for both modes, and a run that fails halfway still shows what it had priced. The cost: a listing that could not be priced is a row in fixed mode (the plan knows it) but only a log line in model mode, because there the failure goes back to the model as a tool error and the log entry has no url.
- **Several hooks need a policy, and every policy loses something.** With "all hooks must work", a retry after a webhook failure would write the file line twice. With "at least one must work", which is what `fan_out` does, the planner marks the deal as seen after the file succeeded, so a webhook that was down is never retried for that deal; it is only a warning in the log and in the alerts box. I chose the second and wrote it down as a limit rather than hiding it.
- **Keep the secret out of the error, and out of the traceback.** An error from a sender can carry the url (my test's sender does it on purpose), and `raise ... from err` prints the original error under the new one. The hook scrubs the url from the message and raises `from None`; one of my mutation runs, which changed that to `from err`, is caught by a test. The two `urllib` errors I saw (`HTTP Error 500` and `Connection refused`) do not contain the url, so the scrubbing protects against other senders, not against the default one.
- **A test that talks to localhost still has to deal with proxies.** `urllib.request.urlopen` obeys `http_proxy`, and the global opener it builds on the first call keeps the proxy settings it saw then. The sandbox I worked in lists localhost in `no_proxy`, so nothing failed here; I only saw the problem by pointing `http_proxy` at a dead address and emptying `no_proxy`, which made 2 of the 3 real-sender tests fail. The fixture now clears the proxy variables, sets `NO_PROXY` and resets the cached opener (I did not find a case where that last line alone mattered), and the demo installs an opener with no proxy for the same reason.
- **Run the real Gradio, not only the handlers.** The handlers and the layout are tested without a browser, and one test launches the page on a free port with Gradio 6.34 and calls the buttons through `gradio_client`. It showed that the click events got the names `/lambda` and `/lambda_1`, so they now have `api_name="run"` and `"forget"`. It also showed that a Dataframe comes back from the API as `{"headers", "data", "metadata"}`, which the test accepts.
- **An error should leave things as they were.** My first `forget()` cleared the memory and then wrote the file; if the write failed, the page said "error" but the deals were already forgotten. It now writes the empty file first, and a test checks that after a failed write the memory is untouched.
- **Test by breaking the code, again.** I changed the capstone source in 45 ways, in two rounds. The first round of 30 left four alive, and each pointed at a real gap: a `file://localhost/...` url (a `file` scheme slipped past because my test urls had no host), table order when the feed already comes in discount order, a discount exactly equal to the threshold, and the page launching on `0.0.0.0`. The second round (14 new ones, and those four again) left one alive: on a real feed, `--threshold` was never checked to reach the session. After the new tests all 45 are caught. One more change (the file hook's `ensure_ascii`) was dropped because my edit did not match the source. The mutants are ones I thought of, so this shows those gaps are closed, not that none are left.

## Limits

- **Never run against a real model, a real feed or a real notification service.** The "model" is a rule-based stand-in or a scripted transport; the prices are made up. The webhook was tested against a small server on this computer (a real POST over HTTP, including a 500 and a refused connection), not against Slack, Discord, ntfy or anything else. The body is `{"text": ..., ...}`; a service that wants another shape needs another small hook.
- **Gradio 6.34 only.** `pyproject.toml` says `gradio>=5`, and I used only plain components (Blocks, Radio, Slider, Button, Dataframe, Textbox), but Gradio 5 was not tried. The page was launched and clicked through `gradio_client`; I did not look at it in a browser.
- **No password, one shared session.** The page is bound to this computer. Everyone who opens it shares one planner, one "already alerted" memory and one log, so two people see each other's runs. Do not bind it to a network address without putting authentication in front.
- **At least one hook, not all.** See "What I learned": a hook that fails while another succeeds is not retried.
- **In model mode the table has no "could not price" rows**, and the stand-in model's summary quotes the planner's error text as it is.
- **Alerts are one per run**, the Day 29 default, and the "already alerted" file is plain JSON; two processes using the same file can alert twice.
- **The offline estimators know the catalogue by construction.** Two of the three are Day 22 baselines trained on 25 made-up products and one is a rule written from the same tables that generated them, so the demo's prices say nothing about real products.
- **Only Python 3.13 was used here**, and CI runs 3.12 without Gradio or pydantic, so the page tests and the real-feed tests run only where those are installed.
