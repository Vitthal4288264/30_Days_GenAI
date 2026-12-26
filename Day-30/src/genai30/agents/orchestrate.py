"""Day 29, part 5: tool orchestration. The planner's three steps as tools for a chat model (the Day 7 registry)."""

from __future__ import annotations

from ..llm.client import LLMError
from ..tools.registry import ToolRegistry, ToolRun, run_tools
from .planner import PlanningAgent


def planner_tools(agent: PlanningAgent) -> ToolRegistry:
    """The three steps as tools. A refused step raises, and the registry turns that into text the model can read."""
    registry = ToolRegistry()

    @registry.register
    def scan_for_deals() -> list:
        """Look for new listings. Returns the title, listed price and url of each one not alerted before."""
        return [{"title": c.title, "price": c.price, "url": c.url} for c in agent.scan()]

    @registry.register
    def estimate_price(url: str) -> dict:
        """Estimate what a scanned listing is worth and how far below that its price is.

        Args:
            url: The url of a listing returned by scan_for_deals.
        """
        found = agent.estimate(url)
        return {"estimate": round(found.estimate.price, 2), "listed_price": found.candidate.price,
                "discount": round(found.discount, 2), "estimators_disagree_by": round(found.estimate.spread, 2)}

    @registry.register
    def send_alert(url: str) -> str:
        """Tell the user about one deal. Refused unless it was priced and its discount beats the threshold.

        Args:
            url: The url of a listing that estimate_price has priced.
        """
        return f"alert sent for {agent.alert(url).candidate.title}"

    return registry


SYSTEM = ("You are a deal-hunting agent with three tools. Call scan_for_deals, then estimate_price for the listings "
          "that look most promising, then send_alert for the single best one, but only if its discount is more than "
          "${threshold}. If none is, send no alert. Finish with one sentence saying what you did.")


def orchestrate(client, agent: PlanningAgent, max_rounds: int = 8, **options: object) -> ToolRun:
    """Let a chat model call the steps. Every call lands in the agent's log, and the run ends with the model's summary."""
    agent.start()
    messages = [{"role": "system", "content": SYSTEM.replace("{threshold}", f"{agent.threshold:,.2f}")},
                {"role": "user", "content": "Look for a bargain now."}]
    agent.log.info("model takes over", max_rounds=max_rounds)
    try:
        run = run_tools(client, messages, planner_tools(agent), max_rounds=max_rounds, **options)
    except LLMError as err:
        agent.log.error("model run failed", why=str(err))
        raise
    agent.log.info("model finished", rounds=run.rounds, tools=[c.name for c in run.calls], answer=run.answer[:120])
    return run
