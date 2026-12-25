"""Day 29: a small team of agents (scan, estimate, alert) run by a planner, with one shared log.

Importing this package does not import pydantic; only ``deals_scan`` needs it, when it runs (``pip install -e .[structured]``).
"""

from .ensemble import EnsembleAgent, EnsembleError, Estimate, Estimator, from_regressor, llm_estimator, parse_dollars
from .log import AgentLog, AgentLogger, LogEntry
from .orchestrate import orchestrate, planner_tools
from .planner import Candidate, Opportunity, Plan, PlanningAgent
from .support import deals_scan, format_plan, load_seen, save_seen
from .weights import nonneg_weights, solve

__all__ = [
    "AgentLog",
    "AgentLogger",
    "Candidate",
    "EnsembleAgent",
    "EnsembleError",
    "Estimate",
    "Estimator",
    "LogEntry",
    "Opportunity",
    "Plan",
    "PlanningAgent",
    "deals_scan",
    "format_plan",
    "from_regressor",
    "llm_estimator",
    "load_seen",
    "nonneg_weights",
    "orchestrate",
    "parse_dollars",
    "planner_tools",
    "save_seen",
    "solve",
]
