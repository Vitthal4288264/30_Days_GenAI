"""Command line.

``python -m genai30.capstone`` opens the offline demo (made-up products, a stand-in model, no keys).
``python -m genai30.capstone feed.json prices.jsonl --provider ollama --seen seen.json`` uses your own feed and prices.
The page listens on this computer only (127.0.0.1) and has no password. Alerts also go to the console, to
``--alert-file``, and to the webhook in ``$GENAI30_ALERT_WEBHOOK`` (an environment variable, so the secret url stays
out of shell history).
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Callable, Sequence

from ..agents.ensemble import EnsembleAgent, from_regressor, llm_estimator
from ..agents.log import AgentLog
from ..agents.support import deals_scan
from ..llm.client import PROVIDERS, ChatClient, Transport
from ..pricing.models import MeanBaseline, RidgeBaseline
from .app import build_app
from .notify import Hook, console_hook, file_hook, hooks_from_env
from .offline import demo_session
from .session import AgentSession


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m genai30.capstone", description="The deal-hunting agents in a web page.")
    p.add_argument("feed", nargs="?", help='JSON list of {"title", "description", "url"}; leave out (with prices) for the offline demo')
    p.add_argument("prices", nargs="?", help='JSONL of {"text", "price"} to train and weigh the estimators (at least 10 lines)')
    p.add_argument("--provider", default="ollama", choices=sorted(PROVIDERS))
    p.add_argument("--model", help="default: $<PROVIDER>_MODEL")
    p.add_argument("--threshold", type=float, default=50.0, help="alert only when estimate minus price is more than this")
    p.add_argument("--limit", type=int, default=5, help="most deals the scanner may pick")
    p.add_argument("--llm-estimate", action="store_true", help="add the chat model as another estimator")
    p.add_argument("--seen", help="JSON file of urls already alerted; read now, rewritten after every run")
    p.add_argument("--alert-file", help="also append every alert to this JSONL file")
    p.add_argument("--port", type=int, default=7860)
    return p


def real_session(args: argparse.Namespace, hooks: dict[str, Hook], transport: Transport | None) -> AgentSession:
    from ..agents.__main__ import _training_data  # the Day 29 split: four fifths to train, every fifth row held back for the weights
    from ..deals.scanner import load_feed  # needs pydantic

    client = ChatClient(args.provider, model=args.model, transport=transport)
    listings = load_feed(args.feed)
    (fit_x, fit_y), (held_x, held_y) = _training_data(args.prices, "text", "price")
    estimators = {"median": from_regressor(MeanBaseline("median").fit(fit_x, fit_y)),
                  "ridge": from_regressor(RidgeBaseline(log_target=True).fit(fit_x, fit_y))}
    if args.llm_estimate:
        estimators["model"] = llm_estimator(client)
    ensemble = EnsembleAgent(estimators, log=AgentLog())
    ensemble.fit_weights(held_x, held_y)
    return AgentSession(deals_scan(client, listings, args.limit), ensemble, hooks, client, args.threshold, args.seen)


def _launch(app: Any, port: int) -> None:
    app.launch(server_name="127.0.0.1", server_port=port)


def main(argv: Sequence[str] | None = None, *, transport: Transport | None = None,
         launch: Callable[[Any, int], None] = _launch) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if (args.feed is None) != (args.prices is None):
        parser.error("give both feed.json and prices.jsonl, or neither for the offline demo")
    try:
        hooks: dict[str, Hook] = {"console": console_hook(), **hooks_from_env()}
        if args.alert_file:
            hooks["file"] = file_hook(args.alert_file)
        if args.feed is None:
            session = demo_session(hooks, args.seen, args.threshold)
        else:
            session = real_session(args, hooks, transport)
        app = build_app(session)
    except ImportError as err:
        print(f"failed: {err} (the page needs gradio, a real feed needs pydantic: pip install -e .[ui,structured])", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as err:  # RuntimeError covers LLMError and EnsembleError
        print(f"failed: {err}", file=sys.stderr)
        return 1
    print(session.info())
    launch(app, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
