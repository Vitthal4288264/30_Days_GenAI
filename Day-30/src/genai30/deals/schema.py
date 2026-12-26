"""The shapes a deal scanner expects back from a model, written as Pydantic models.

Validation context (``model_validate_json(..., context=...)``) carries facts the model cannot know it broke:
``urls`` is the set of links that were in the feed, ``limit`` is how many deals were asked for.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

try:
    from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator
except ImportError as err:  # pragma: no cover - depends on the environment
    raise ImportError("Day 28 needs pydantic: pip install -e .[structured]") from err

# "$1,299.00", "49.99", "USD 5", "5 USD": one number, optional currency, optional thousands commas.
_PRICE = re.compile(r"^(?:US\$|\$|USD)?\s*(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(?:USD)?$", re.IGNORECASE)


def parse_price(value: object) -> object:
    """Turn what models really write into a number; leave anything else for Pydantic to reject."""
    if isinstance(value, bool):
        raise ValueError("price must be a number, not true or false")
    if isinstance(value, str):
        match = _PRICE.match(value.strip())
        if not match:
            raise ValueError("price must be a single number such as 49.99")
        return float(match.group(1).replace(",", "") + (match.group(2) or ""))
    return value


class Deal(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=3, max_length=120, description="product name")
    summary: str = Field(min_length=10, max_length=400, description="one or two sentences on why it is a good deal")
    price: float = Field(gt=0, allow_inf_nan=False, description="the listed price in dollars, one number")
    url: str = Field(description="the listing's link, copied exactly from the feed")

    @field_validator("price", mode="before")
    @classmethod
    def _price_text(cls, value: object) -> object:
        return parse_price(value)

    @field_validator("url")
    @classmethod
    def _url_in_feed(cls, value: str, info: ValidationInfo) -> str:
        parts = urlparse(value)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("url must be a full http(s) link")
        feed = (info.context or {}).get("urls")
        if feed is not None and value not in feed:
            raise ValueError("url is not in the feed; copy a link from the listings exactly")
        return value


class DealSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deals: list[Deal] = Field(min_length=1, max_length=10, description="the best deals, best first")

    @model_validator(mode="after")
    def _distinct_and_few(self, info: ValidationInfo) -> "DealSelection":
        urls = [deal.url for deal in self.deals]
        repeated = sorted({url for url in urls if urls.count(url) > 1})
        if repeated:
            raise ValueError(f"each deal must be a different listing; repeated: {', '.join(repeated)}")
        limit = (info.context or {}).get("limit")
        if limit is not None and len(self.deals) > limit:
            raise ValueError(f"asked for at most {limit} deals, got {len(self.deals)}")
        return self
