"""Offline demo: estimators with fitted weights, a planner that alerts on the best deal, and a scripted model
that does the same job through tools. The products and replies are made up, so nothing is downloaded or paid for.

Run: python Day-29/demo.py
"""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from genai30.agents import (  # noqa: E402
    AgentLog, Candidate, EnsembleAgent, PlanningAgent, format_plan, from_regressor, orchestrate)
from genai30.llm import ChatClient  # noqa: E402
from genai30.pricing import MeanBaseline, RidgeBaseline, synthetic_items  # noqa: E402
from genai30.pricing.sample import PRODUCTS, TIERS  # noqa: E402
from genai30.tools.registry import fake_tool_transport, tool_call  # noqa: E402


def catalogue_rule(use_tier):
    """An estimator that knows what a product usually costs and, if asked, what its tier does to the price."""
    def estimate(text):
        words = text.split()  # whole words: "phone" must not match inside "headphones"
        for name, base in PRODUCTS.items():
            if name in words:
                return base * next((m for tier, m in TIERS.items() if use_tier and tier in words), 1.0)
        raise ValueError("no known product in the text")
    return estimate


def build_ensemble(log):
    items = synthetic_items(300, seed=1)
    small, held, test = items[:25], items[25:125], items[125:]
    texts, prices = [i["text"] for i in small], [i["price"] for i in small]
    estimators = {"median": from_regressor(MeanBaseline("median").fit(texts, prices)),
                  "ridge": from_regressor(RidgeBaseline(log_target=True).fit(texts, prices)),
                  "catalogue": catalogue_rule(False), "tier rule": catalogue_rule(True)}
    # three of the four must answer: a product that only the two blind estimators (median, ridge) can price is refused
    ensemble = EnsembleAgent(estimators, min_answers=3, log=log)
    return ensemble, held, test, estimators


def show_estimators(log):
    print("== four estimators, and how much each is trusted ==")
    ensemble, held, test, estimators = build_ensemble(log)
    weights = ensemble.fit_weights([i["text"] for i in held], [i["price"] for i in held])

    scorer = EnsembleAgent(estimators, weights=weights)  # its own log, so 175 scoring calls do not fill the shared one

    def mae(predict):
        return statistics.fmean(abs(predict(i["text"]) - i["price"]) for i in test)

    for name, estimator in estimators.items():
        print(f"  {name:<10} weight {weights[name]:.2f}   mean error ${mae(estimator):7.2f}")
    print(f"  equal weights                mean error ${mae(lambda t: statistics.fmean(f(t) for f in estimators.values())):7.2f}")
    print(f"  fitted weights               mean error ${mae(lambda t: scorer.estimate(t).price):7.2f}   (on {len(test)} prices nobody trained on)")
    return ensemble


FEED = [
    Candidate("Premium wireless laptop", "premium wireless laptop new", 890.0, "https://shop.example/laptop"),
    Candidate("Budget phone", "budget phone black", 180.0, "https://shop.example/phone"),
    Candidate("Standard monitor", "standard monitor boxed", 240.0, "https://shop.example/monitor"),
    Candidate("Premium waterproof headphones", "premium waterproof headphones with warranty", 150.0, "https://shop.example/headphones"),
    Candidate("Mystery gadget", "mystery gadget silver", 40.0, "https://shop.example/gadget"),
]


def alert(found):
    print(f"  >> ALERT: {found.candidate.title} for ${found.candidate.price:,.2f}, worth about ${found.estimate.price:,.2f}")


def show_planner(ensemble):
    print("\n== the planner: scan, price everything new, alert on the best (threshold $50; the ensemble's typical error is about $40, so small discounts are noise) ==")
    agent = PlanningAgent(lambda: FEED, ensemble, alert, threshold=50.0)
    for number in (1, 2, 3):
        print(f"\nrun {number}")
        print(format_plan(agent.run()))


def show_model_in_charge(ensemble):
    print("\n== the same steps as tools, with a scripted model deciding the order ==")
    link = {c.title: c.url for c in FEED}
    transport = fake_tool_transport(
        [tool_call("scan_for_deals", {}, "1")],
        [tool_call("estimate_price", {"url": link["Standard monitor"]}, "2"),
         tool_call("estimate_price", {"url": link["Premium wireless laptop"]}, "3")],
        [tool_call("send_alert", {"url": link["Standard monitor"]}, "4")],  # a small discount: the planner refuses
        [tool_call("send_alert", {"url": link["Premium wireless laptop"]}, "5")],
        "I alerted you about the premium wireless laptop; the monitor was not cheap enough.")
    client = ChatClient("ollama", model="scripted", transport=transport)
    agent = PlanningAgent(lambda: FEED, ensemble, alert, threshold=50.0)
    run = orchestrate(client, agent)
    for tool, reply in zip(run.calls, [m for m in run.messages if m["role"] == "tool"]):
        print(f"  {tool.name:<15} {'ok     ' if tool.ok else 'REFUSED'} {reply['content'][:96]}")
    print(f"  model says: {run.answer}")


def show_log(log):
    print("\n== the shared log (last 12 lines) ==")
    print("\n".join(log.format().splitlines()[-12:]))
    print(f"\n{len(log.entries)} entries: {len(log.where(level='warning'))} warnings, {len(log.where(level='error'))} errors; "
          f"{len(log.to_jsonl().splitlines())} lines as JSONL")


if __name__ == "__main__":
    log = AgentLog()
    ensemble = show_estimators(log)
    show_planner(ensemble)
    show_model_in_charge(ensemble)
    show_log(log)
