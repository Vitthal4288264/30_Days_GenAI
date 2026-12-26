"""Day 30, part 3: a session that needs no files, no keys and no network, so the whole app can be tried at once.

The products are made up (Day 22), the estimators are two Day 22 baselines and a catalogue rule, and the "model" is a
rule-based stand-in that follows the tool loop (not a language model). It always asks to alert about the biggest
discount, whatever the threshold, so you can watch the planner's rules refuse it.
"""

from __future__ import annotations

import json

from ..agents.ensemble import EnsembleAgent, from_regressor
from ..agents.log import AgentLog
from ..agents.planner import Candidate
from ..llm.client import ChatClient, Transport
from ..pricing.models import MeanBaseline, RidgeBaseline
from ..pricing.sample import PRODUCTS, TIERS, synthetic_items
from ..tools.registry import tool_call
from .notify import Hook, console_hook
from .session import AgentSession

FEED = [
    Candidate("Premium wireless laptop", "premium wireless laptop new", 890.0, "https://shop.example/laptop"),
    Candidate("Budget phone", "budget phone black", 180.0, "https://shop.example/phone"),
    Candidate("Standard monitor", "standard monitor boxed", 240.0, "https://shop.example/monitor"),
    Candidate("Premium waterproof headphones", "premium waterproof headphones with warranty", 150.0, "https://shop.example/headphones"),
    Candidate("Mystery gadget", "mystery gadget silver", 40.0, "https://shop.example/gadget"),  # no estimator knows it
]


def catalogue(text: str) -> float:
    """What the product and its tier usually cost. Whole words only: "phone" must not match inside "headphones"."""
    words = text.split()
    for name, base in PRODUCTS.items():
        if name in words:
            return base * next((m for tier, m in TIERS.items() if tier in words), 1.0)
    raise ValueError("no known product in the text")


def _reply(content: str | None = None, calls: list[dict] | None = None) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}}]}


def stand_in_model() -> Transport:
    """Reads only the tool results in the conversation: scan, price what the scan returned, ask for the best alert, summarise."""

    def transport(url: str, headers: dict, payload: dict) -> dict:
        history = payload["messages"]
        names = [c["function"]["name"] for m in history for c in m.get("tool_calls") or []]
        results = {m["tool_call_id"]: m["content"] for m in history if m["role"] == "tool"}
        if "scan_for_deals" not in names:
            return _reply(calls=[tool_call("scan_for_deals", {}, "scan")])
        found = json.loads(results["scan"])
        if not isinstance(found, list) or not found:
            return _reply("The scan found nothing new." if isinstance(found, list) else f"The scan failed: {results['scan'][:100]}")
        if "estimate_price" not in names:
            return _reply(calls=[tool_call("estimate_price", {"url": item["url"]}, f"est{n}") for n, item in enumerate(found)])
        worth = {item["url"]: json.loads(results[f"est{n}"]).get("discount") for n, item in enumerate(found)}
        worth = {u: d for u, d in worth.items() if d is not None}  # an estimate that failed has no discount
        if not worth:
            return _reply("I could not price any of the listings.")
        if "send_alert" not in names:
            return _reply(calls=[tool_call("send_alert", {"url": max(worth, key=worth.get)}, "alert")])
        refusal = json.loads(results["alert"]).get("error") if results["alert"].startswith("{") else None
        outcome = f"The planner refused it: {refusal}" if refusal else results["alert"]
        return _reply(f"I priced {len(worth)} listing(s) and asked to alert about the biggest discount. {outcome}")

    return transport


def demo_session(hooks: dict[str, Hook] | None = None, seen_path: str | None = None, threshold: float = 50.0, seed: int = 1) -> AgentSession:
    items = synthetic_items(300, seed=seed)
    small, held = items[:25], items[25:125]  # the baselines learn from 25 products; the weights are fitted on 100 others
    texts, prices = [i["text"] for i in small], [i["price"] for i in small]
    estimators = {"median": from_regressor(MeanBaseline("median").fit(texts, prices)),
                  "ridge": from_regressor(RidgeBaseline(log_target=True).fit(texts, prices)), "catalogue": catalogue}
    ensemble = EnsembleAgent(estimators, min_answers=3, log=AgentLog())  # all three must answer, so the blind two cannot price a stranger
    ensemble.fit_weights([i["text"] for i in held], [i["price"] for i in held])
    client = ChatClient("ollama", model="stand-in", transport=stand_in_model())
    return AgentSession(lambda: FEED, ensemble, hooks or {"console": console_hook()}, client, threshold, seen_path)
