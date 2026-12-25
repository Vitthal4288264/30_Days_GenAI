"""Command line: ``python -m genai30.agents feed.json prices.jsonl --provider ollama --threshold 50``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from ..llm.client import PROVIDERS, ChatClient, Transport
from ..pricing.compare import to_xy
from ..pricing.models import MeanBaseline, RidgeBaseline
from .ensemble import EnsembleAgent, from_regressor, llm_estimator
from .log import AgentLog
from .orchestrate import orchestrate
from .planner import Opportunity, PlanningAgent
from .support import deals_scan, format_plan, load_seen, save_seen


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m genai30.agents", description="Scan a feed, price each deal with an ensemble, alert on the best.")
    p.add_argument("feed", help='JSON list of {"title", "description", "url"} objects')
    p.add_argument("prices", help="JSONL of products with known prices, to train the estimators and fit their weights")
    p.add_argument("--provider", default="ollama", choices=sorted(PROVIDERS))
    p.add_argument("--model", help="default: $<PROVIDER>_MODEL")
    p.add_argument("--threshold", type=float, default=50.0, help="alert only when estimate minus price is more than this")
    p.add_argument("--limit", type=int, default=5, help="most deals the scanner may pick")
    p.add_argument("--llm-estimate", action="store_true", help="add the chat model as a third estimator")
    p.add_argument("--orchestrate", action="store_true", help="let the model call scan, estimate and alert itself")
    p.add_argument("--seen", help="JSON file of urls already alerted; read before and written after the run")
    p.add_argument("--log", help="write the agent log here as JSONL")
    p.add_argument("--verbose", action="store_true", help="print each log line to stderr as it happens")
    p.add_argument("--text-field", default="text")
    p.add_argument("--price-field", default="price")
    return p


def _training_data(path: str, text_field: str, price_field: str):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise ValueError(f"{path} line {number}: {err}") from err
    texts, prices = to_xy(rows, text_field, price_field)
    if len(rows) < 10:
        raise ValueError(f"{path} has {len(rows)} usable records; at least 10 are needed to train and then weigh the estimators")
    held = range(0, len(rows), 5)  # every fifth record is kept back to fit the weights
    fit = [i for i in range(len(rows)) if i not in held]
    return ([texts[i] for i in fit], [prices[i] for i in fit]), ([texts[i] for i in held], [prices[i] for i in held])


def _alert(found: Opportunity) -> None:
    print(f"ALERT: {found.candidate.title} is ${found.candidate.price:,.2f}, worth about ${found.estimate.price:,.2f} "
          f"(${found.discount:,.2f} less)\n       {found.candidate.url}")


def main(argv: Sequence[str] | None = None, *, transport: Transport | None = None) -> int:
    args = _parser().parse_args(argv)
    log = AgentLog(echo=(lambda line: print(line, file=sys.stderr)) if args.verbose else None)
    try:
        from ..deals.scanner import load_feed  # needs pydantic, like the scanner

        client = ChatClient(args.provider, model=args.model, transport=transport)
        listings = load_feed(args.feed)
        (fit_x, fit_y), (held_x, held_y) = _training_data(args.prices, args.text_field, args.price_field)
        estimators = {"median": from_regressor(MeanBaseline("median").fit(fit_x, fit_y)),
                      "ridge": from_regressor(RidgeBaseline(log_target=True).fit(fit_x, fit_y))}
        if args.llm_estimate:
            estimators["model"] = llm_estimator(client)
        ensemble = EnsembleAgent(estimators, log=log)
        weights = ensemble.fit_weights(held_x, held_y)
        print("weights: " + ", ".join(f"{name} {w:.2f}" for name, w in weights.items()))
        seen = load_seen(args.seen) if args.seen else set()
        agent = PlanningAgent(deals_scan(client, listings, args.limit), ensemble, _alert, args.threshold, seen, log=log)
        if args.orchestrate:
            print(orchestrate(client, agent).answer)
        else:
            print(format_plan(agent.run()))
        if args.seen:
            save_seen(args.seen, seen)
        if args.log:
            log.save(args.log)
    except ImportError as err:
        print(f"failed: {err} (the deal scanner needs pydantic: pip install -e .[structured])", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as err:  # RuntimeError covers LLMError, EnsembleError and StructuredOutputError
        print(f"failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
