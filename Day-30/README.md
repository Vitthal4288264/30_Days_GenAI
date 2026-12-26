# Day 30: Capstone: the agents in a Gradio page, with a notification hook

A self-contained snapshot. The page builds on the Day 29 agents, so Day 28 and Day 29 are carried forward unchanged (the `deals`, `agents`, `llm`, `tools` and `pricing` packages, and their tests), and the new `capstone` package is added on top. The page needs Gradio (`pip install gradio`, or `pip install -e .[ui]` from the repository root); a real feed needs pydantic for the Day 28 scanner (`pip install -e .[structured]`). The offline demo needs neither a key nor a network (only localhost). The full write-up is in [`days/day30_capstone/README.md`](../days/day30_capstone/README.md).

## What was built

- `src/genai30/capstone/notify.py`: the notification hook. `console_hook`, `file_hook` (a JSON line per alert), `webhook_hook` (a JSON POST; the url is never shown in an error or the log), `fan_out` (all hooks run; it raises only when every one fails, so the planner retries the deal next run) and `hooks_from_env` (`GENAI30_ALERT_FILE`, `GENAI30_ALERT_WEBHOOK`).
- `src/genai30/capstone/session.py`: `AgentSession`. `run(mode, threshold)` runs the planner in a fixed order or lets a chat model call the same steps as tools, and returns a `RunReport` (summary, table rows, alert lines, this run's log). A failed run is a report with `ok=False`; a second run during a run raises `SessionBusy`; `forget()` clears the "already alerted" memory.
- `src/genai30/capstone/app.py`: `build_app(session)` makes the Gradio page; `handle_run` and `handle_forget` are the plain functions behind its buttons.
- `src/genai30/capstone/offline.py`: `demo_session()`, five made-up listings, three estimators with fitted weights and a rule-based stand-in model (not a language model) that always asks to alert about the biggest discount, so the planner's refusals can be watched.
- `src/genai30/capstone/__main__.py`: `python -m genai30.capstone` (the offline demo) or `... feed.json prices.jsonl --provider ollama` (your own data). The page listens on `127.0.0.1` only and has no password.
- `src/genai30/agents/`, `deals/`, `llm/`, `tools/`, `pricing/`: Days 29, 28, 1-5, 7-8 and 22, unchanged.
- `tests/test_day28_structured_outputs.py` (116 tests), `tests/test_day29_multi_agent_planner.py` (147 tests) and `tests/test_day30_capstone.py` (104 tests), all offline.

## How to run

```bash
# from the repository root
pytest Day-30                                   # 367 passed with pydantic and Gradio installed; 227 passed and 25 skipped without them
python Day-30/demo.py                           # three alert hooks, three button clicks, a refusal, a dead webhook
PYTHONPATH=Day-30/src python -m genai30.capstone   # the page, on http://127.0.0.1:7860
PYTHONPATH=Day-30/src python -m genai30.capstone feed.json prices.jsonl --provider openai --model YOUR_MODEL --seen seen.json --alert-file alerts.jsonl
```

## What I learned

- **A page makes the agents' hidden state matter.** The planner keeps what it scanned and priced between its steps, so a second click during a run is refused ("a run is already in progress") instead of letting two runs share that state.
- **Read the table back from the log.** Fixed and model mode both write the same entries (priced, alerted, refused, not delivered), so one function builds the rows for both, and a run that fails halfway still shows what it had priced.
- **Several hooks need a policy.** `fan_out` succeeds when at least one hook delivers, so a webhook that was down for a deal whose file hook worked is not retried; with "all must work" a retry would write the file line twice.
- **Keep the secret out of the error and the traceback.** The webhook url is scrubbed from messages and the error is raised `from None`.
- **Break the code to test the tests.** 45 changes to the source; the first round left four alive, each a real gap, and all 45 are caught now.

## Limits

- Never run against a real model, feed or notification service: the model is a stand-in, the webhook was tried only against a server on this computer, and the prices are made up.
- Gradio 6.34 only, and the page was clicked through `gradio_client`, not looked at in a browser.
- No password and one shared session: everyone who opens the page shares one planner and one "already alerted" memory. It is bound to this computer on purpose.
- A hook that fails while another succeeds is not retried; in model mode a listing that could not be priced shows only in the log.
