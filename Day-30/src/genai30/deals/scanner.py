"""The deal scanner: a feed of listings in, a validated ``DealSelection`` out."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .schema import DealSelection
from .structured import Parsed, ask_structured

SYSTEM = ("You find the best bargains in a feed of product listings. Use only products that appear in the feed. "
          "Take each price from the listing's own text, and copy each url exactly.")


@dataclass(frozen=True)
class Listing:
    title: str
    description: str
    url: str


def load_feed(path: str | Path) -> list[Listing]:
    """Read a JSON list of ``{"title", "description", "url"}`` objects."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("a feed is a JSON list of listings")
    listings = []
    for number, item in enumerate(data, 1):
        if not isinstance(item, dict) or not all(isinstance(item.get(key), str) and item[key] for key in ("title", "description", "url")):
            raise ValueError(f"listing {number} needs a title, a description and a url, all text")
        listings.append(Listing(item["title"], item["description"], item["url"]))
    return listings


def render_feed(listings: list[Listing]) -> str:
    return "\n\n".join(f"{n}. {item.title}\n{item.description}\nurl: {item.url}" for n, item in enumerate(listings, 1))


def scan_deals(client, listings: list[Listing], limit: int = 3, retries: int = 2, **options: object) -> Parsed[DealSelection]:
    """Ask for up to ``limit`` deals. Each url must be one from ``listings``, and a bad reply is sent back with its errors."""
    if not listings:
        raise ValueError("the feed is empty")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    user = f"Pick the {limit} best deals, or fewer if there are not that many.\n\nListings:\n\n{render_feed(listings)}"
    context = {"urls": {item.url for item in listings}, "limit": limit}
    return ask_structured(client, DealSelection, user, system=SYSTEM, context=context, retries=retries, **options)
