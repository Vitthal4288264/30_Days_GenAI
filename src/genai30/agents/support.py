"""Day 29, part 6: the small pieces around the planner: the Day 28 scanner as a source, the "already alerted" file, a printout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .planner import Candidate, Plan


def deals_scan(client, listings, limit: int = 5, retries: int = 2) -> Callable[[], list[Candidate]]:
    """A scan source backed by the Day 28 deal scanner (needs pydantic). Each deal gets its listing's own text to be priced from."""

    def scan() -> list[Candidate]:
        from ..deals.scanner import scan_deals  # imported here so this package works without pydantic

        by_url = {item.url: item for item in listings}
        picked = scan_deals(client, listings, limit=limit, retries=retries).value.deals
        return [Candidate(d.title, by_url[d.url].description, d.price, d.url) for d in picked]

    return scan


def load_seen(path: str | Path) -> set[str]:
    """The urls alerted in earlier runs; an empty set when the file does not exist yet."""
    file = Path(path)
    if not file.exists():
        return set()
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(url, str) for url in data):
        raise ValueError(f"{file} should hold a JSON list of urls")
    return set(data)


def save_seen(path: str | Path, seen: set[str]) -> None:
    Path(path).write_text(json.dumps(sorted(seen), indent=2) + "\n", encoding="utf-8")


def format_plan(plan: Plan) -> str:
    lines = [f"scanned {plan.scanned}, new {plan.fresh}, priced {len(plan.ranked)}, failed {len(plan.failed)}"]
    for o in plan.ranked:
        mark = "*" if o == plan.alerted else " "
        lines.append(f"{mark} listed ${o.candidate.price:>9,.2f}  worth ${o.estimate.price:>9,.2f}  discount {o.discount:>+10,.2f}  {o.candidate.title}")
    lines += [f"  could not price {url}: {why}" for url, why in plan.failed.items()]
    return "\n".join(lines)
