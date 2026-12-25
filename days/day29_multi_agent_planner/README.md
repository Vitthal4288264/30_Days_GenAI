# Day 29: Multi-agent planner: an ensemble price estimator, tool orchestration and an agent log

**Course link:** Week 8, Days 2 and 4 (the ensemble agent and the planning agent).

## What I built

`src/genai30/agents/`. No new dependency. The Day 28 deal scanner is used only when you ask for it (`pip install -e .[structured]`); importing `genai30.agents` does not import pydantic.

- **`log.py`:** `AgentLog`, one log that every agent writes to. `log.bind("planner")` gives an agent its own writer (`info`, `warning`, `error`), each entry keeps the seconds since the log began, and `log.where(agent=, level=)`, `format()`, `to_jsonl()` and `save(path)` read it back. `write(agent, level, message, /, **data)` takes its first three arguments by position only, so a data key may be called `agent` or `level`.
- **`weights.py`:** `nonneg_weights(columns, targets)`, the weights for a blend: never negative, adding up to 1, closest to the targets in least squares. The "adds up to 1" rule is inside the solve (a Lagrange multiplier). While a weight is negative, the most negative column is dropped and the rest solved again. Pure Python (`solve` is a small Gaussian elimination), no numpy.
- **`ensemble.py`:** `EnsembleAgent(estimators, weights=None, min_answers=1)`. An estimator is any function `text -> price`. `estimate(text)` returns `Estimate(price, parts, failed)` with a `spread` (highest answer minus lowest). An estimator that raises, or answers `nan`, infinity or a negative number, is skipped and logged as a warning; the weights are shared out again among those that answered; fewer than `min_answers` raises `EnsembleError`. `fit_weights(texts, prices)` learns the weights from prices nobody trained on. `from_regressor(model)` turns a Day 22 baseline into an estimator, and `llm_estimator(client)` asks a chat model; `parse_dollars` accepts one price (`$1,299.00`, `49.99`, `120 USD`) and refuses a range or two different prices.
- **`planner.py`:** `PlanningAgent(scan, ensemble, notify, threshold=50, seen=None, max_alerts=1)` with three steps: `scan()` (drops urls alerted before and repeats), `estimate(url)` (prices one scanned listing) and `alert(url)` (refused unless the listing was priced, is not already alerted, the cap is not reached and the discount is *more than* the threshold). `run()` does them in a fixed order: price everything new, alert about the biggest discount. A failed `notify` is logged, raised, and the url is not marked as seen, so the next run tries again.
- **`orchestrate.py`:** `planner_tools(agent)` offers the same three steps as tools for a model (`scan_for_deals`, `estimate_price(url)`, `send_alert(url)`) on the Day 7 registry, and `orchestrate(client, agent)` runs the Day 7 tool loop. A refused step comes back to the model as an error it can read. The rules live in the steps, so the tool version cannot do anything the fixed-order version may not.
- **`support.py`:** `deals_scan(client, listings)` is a scan source backed by the Day 28 scanner (each deal gets its listing's own text to be priced from, not the model's summary), `load_seen`/`save_seen` keep the already-alerted urls in a JSON file, and `format_plan` prints a run.
- **`__main__.py`:** `python -m genai30.agents feed.json prices.jsonl --provider ollama --threshold 50`. It trains a median and a ridge baseline on four fifths of `prices.jsonl`, fits the weights on the held-back fifth, scans the feed with the Day 28 scanner, and prints the plan. `--llm-estimate` adds the chat model as a third estimator, `--orchestrate` lets the model call the steps, `--seen`, `--log` and `--verbose` keep or show state. Exit code 1 when the setup is wrong or the scanner never produces a valid reply.

## Try it

```bash
pip install -e .[dev,structured]
pytest tests/test_day29_multi_agent_planner.py   # 147 tests, all offline; 17 of them need pydantic and skip without it
python days/day29_multi_agent_planner/demo.py    # estimators and their weights, three planner runs, a scripted model using the tools, the log
python -m genai30.agents feed.json prices.jsonl --provider openai --model YOUR_MODEL --threshold 50 --seen seen.json --log run.jsonl
```

`feed.json` is the Day 28 feed (a list of `{"title", "description", "url"}`). `prices.jsonl` has one `{"text", "price"}` object per line, at least 10 of them.

From the demo (made-up products, scripted replies; the model's first `send_alert` is about a listing that is not cheap enough):

```
  ridge      weight 0.18   mean error $  86.85
  tier rule  weight 0.82   mean error $  42.01
  equal weights                mean error $  97.16
  fitted weights               mean error $  39.27   (on 175 prices nobody trained on)
...
  send_alert      REFUSED {"error": "send_alert failed: ValueError: discount -$1.34 does not beat the threshold $50.00"}
  send_alert      ok      alert sent for Premium wireless laptop
```

## What I learned

- **Put the rules in the steps, not in whoever calls them.** `run()` and the model's tools call the same three methods, so "must be priced first", "never twice", "at most one alert per run" and "discount above the threshold" hold for both. When the scripted model asks to alert about a listing that is not cheap enough, it is told why and nothing is sent. A model that scans again does not get a fresh alert allowance either; only `start()` (called by `run()` and `orchestrate()`) resets the count.
- **A failing estimator and a failing quorum are different things.** Skipping one that raises keeps the run going, but then two estimators that know nothing about a product can still answer. In the demo the "Mystery gadget" was priced at about $150 by the median and the ridge baseline alone, and it would have been alerted as a $111 bargain. `min_answers=3` makes the ensemble refuse instead, and the plan lists it as "could not price".
- **Fit the weights on rows the estimators did not train on.** Otherwise the estimator that memorised its training data looks best. The command line holds back every fifth record for this (a test checks exactly which rows go where).
- **A blend should be fitted as a blend.** My first version fitted unconstrained non-negative weights and then divided by their sum. That distorts the mix: on the unseen prices the mean error was $49.2, $59.4 and $60.1 (seeds 1 to 3), against $39.3, $51.8 and $52.0 with the "adds up to 1" rule inside the solve. The final version matches the exact best answer (found by trying every subset of columns) in 2,998 of 3,000 random small cases; in the other two the squared error was at most 0.3% higher.
- **Fitted weights beat equal weights clearly, and the best single estimator only about evenly.** Mean error in dollars on 175 prices from `synthetic_items`: seed 1: best single estimator 42.0, fitted 39.3, equal 97.2; seed 2: 50.5, 51.8, 123.9; seed 3: 45.8, 52.0, 99.9. The fitted blend muted the median every time. It did not reliably beat the best estimator, and three seeds cannot show a difference of a few dollars either way.
- **Small numbers have to be judged against their own scale.** My first ridge, 1e-6 of the Gram matrix's size, moved an exactly solvable blend by 2% when the columns were nearly collinear; 1e-9 moves it by about 1e-5. And "singular" in `solve` has to be relative to the matrix, or a system of tiny but fine numbers is refused.
- **A big discount can be an estimator's bug.** My first demo alerted on "premium waterproof headphones" as worth $307. The generator's own rule says about $178. The cause was my catalogue rule matching the word "phone" inside "headphones" and pricing headphones as phones. The ensemble gave the tier rule about a fifth of the weight, which was enough to lift the answer from about $190 to $307. I only saw it because I could compare with the rule behind the data. Both helpers now match whole words.
- **A threshold has to sit above the estimate's own error.** The ensemble's mean error is about $40 here, so a $50 threshold is barely above noise. The log keeps each estimate's `spread` so this can be looked at, but nothing uses it yet.
- **Test by breaking the code.** I changed the source in 29 ways (a threshold test with `>=`, a seen-set copied with `or`, a retry count off by one, a cap off by one, the wrong column dropped, weights adding up to 2, a listing's summary used instead of its text, and so on) and ran the tests after each: all 29 were caught. An earlier pass over an earlier version caught 24 of 27 and showed three gaps (an alert exactly at the threshold, the drop order of negative weights, training on the held-back rows), which now have tests. One experiment was spoiled by a stale `.pyc`: a mutant that swapped `max` and `min` kept running after the file was restored, because Python reused the cached bytecode of a same-size file. Clear `__pycache__` between runs.

## Limits

- **Never run against a real model or a real feed.** Every model reply in the tests and the demo is scripted. I do not know how often a real model calls `send_alert` too early, whether small local models cope with three tools, or whether the `llm_estimator` prompt gets a clean single price from them.
- **The prices are made up.** The estimators are Day 22 baselines trained on `synthetic_items`, and two of them are rules written from the same tables that generated the data, so the data favour them. The results show how the weights behave, not how good the estimators would be on real products.
- **The blend is a weighted mean.** It stays between its estimators and is never scaled up or down, so a bias that all of them share is not corrected. The "drop the most negative column" rule is a heuristic, not an exact solver.
- **Disagreement is logged, not acted on.** `Estimate.spread` is in the log and in the tool result, but a deal whose estimators disagree by $1,000 is alerted just like one where they agree, if the mean passes the threshold. Not built.
- **The model sees titles, prices and urls only.** The tool result leaves out the descriptions, so the model cannot judge a listing itself; it relies on the ensemble.
- **Alerts are one per run by default, and the "already alerted" file is plain JSON.** Two runs at the same time can alert twice. The default `notify` in the command line prints; a real notification hook is for Day 30.
- **CI skips the scanner tests.** The workflow installs `.[dev]`, which has no pydantic, so 17 of the 147 tests skip there (the rest run). They pass with the `structured` extra.
- **Only Python 3.13 was used.** `pyproject.toml` says `>=3.10`, and the code uses nothing newer, but older versions were not tried.
