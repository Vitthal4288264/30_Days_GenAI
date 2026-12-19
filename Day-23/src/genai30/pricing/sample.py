"""Day 22: made-up products with prices that follow a rule, so a baseline's score can be checked.

Price = base price of the product x a multiplier for the brand tier x a multiplier per feature, plus noise.
Because the effects multiply, a model that adds word weights does worse than one that adds them in log space.
"""

from __future__ import annotations

import random

PRODUCTS = {"laptop": 700.0, "phone": 450.0, "monitor": 250.0, "headphones": 90.0, "kettle": 35.0, "backpack": 50.0}
TIERS = {"premium": 1.8, "standard": 1.0, "budget": 0.55}
FEATURES = {"wireless": 1.15, "refurbished": 0.7, "waterproof": 1.1, "compact": 0.9, "touchscreen": 1.25}
FILLER = ["new", "black", "silver", "boxed", "popular", "2024 model", "with warranty"]


def synthetic_items(n: int, seed: int = 0, noise: float = 0.08) -> list[dict]:
    """``n`` records ``{"text", "price", "product"}``; the same seed gives the same list."""
    rng = random.Random(f"items:{seed}")
    items = []
    for _ in range(n):
        product, tier = rng.choice(list(PRODUCTS)), rng.choice(list(TIERS))
        features = rng.sample(list(FEATURES), rng.randint(0, 2))
        price = PRODUCTS[product] * TIERS[tier]
        for feature in features:
            price *= FEATURES[feature]
        price *= max(0.2, rng.gauss(1.0, noise))
        words = [tier, *features, product, rng.choice(FILLER)]
        items.append({"text": " ".join(words), "price": round(price, 2), "product": product})
    return items
