"""Offline demo: a scripted "model" that gets the answer wrong twice, and what the retry loop shows it.

The listings are made up and the replies are scripted, so nothing is downloaded or paid for.
Run: python Day-28/demo.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pydantic import ValidationError  # noqa: E402

from genai30.deals.scanner import Listing, scan_deals  # noqa: E402
from genai30.deals.schema import Deal  # noqa: E402
from genai30.deals.structured import ScriptedTransport, StructuredOutputError  # noqa: E402
from genai30.llm import ChatClient  # noqa: E402

FEED = [
    Listing("Aurora 27-inch 4K monitor", "Was $449.00, now $279.00 for two days. IPS panel, 60 Hz.", "https://deals.example.com/p/101"),
    Listing("Tessel mechanical keyboard", "Tenkeyless, hot-swap switches. $89.90, regular price $139.", "https://deals.example.com/p/102"),
    Listing("Nimbus noise-cancelling headphones", "USD 1,049.00. Studio grade, includes the case.", "https://deals.example.com/p/103"),
    Listing("Pebble desk lamp", "Warm light, USB-C. Only $24 while stock lasts (list price $36).", "https://deals.example.com/p/104"),
    Listing("Atlas 40 L travel backpack", "Carry-on size. $64.50 today, usually $95.", "https://deals.example.com/p/105"),
]


def deal(n, title, summary, price):
    return {"title": title, "summary": summary, "price": price, "url": f"https://deals.example.com/p/{n}"}


MONITOR = deal(101, "Aurora 27-inch 4K monitor", "38 percent off for two days.", "$279.00")
LAMP = deal(104, "Pebble desk lamp", "A third off the list price.", "$24")
BACKPACK = deal(105, "Atlas 40 L travel backpack", "Carry-on size, 32 percent off.", 64.5)
KEYBOARD = deal(102, "Tessel mechanical keyboard", "35 percent off a hot-swap board.", "89.90")

REPLIES = [
    # 1: chatty, a price range, a link that is not in the feed, and a key nobody asked for
    "Sure! Here are the best deals:\n```json\n" + json.dumps({"deals": [
        {**MONITOR, "price": "from $279 to $299", "rating": 5},
        {**LAMP, "url": "https://deals.example.com/p/999"},
    ]}) + "\n```\nLet me know if you want more!",
    # 2: every field is fine now, but four deals were asked for three
    json.dumps({"deals": [MONITOR, LAMP, BACKPACK, KEYBOARD]}),
    # 3: right
    json.dumps({"deals": [MONITOR, KEYBOARD, BACKPACK]}),
]


def show_values() -> None:
    print("== what a price may look like ==")
    for value in ["$1,299.00", "USD 12", 49.99, "free", "from $10 to $20", "0", True]:
        try:
            print(f"  {value!r:>20} -> {Deal(title='A title', summary='A summary line.', price=value, url='https://x.example/1').price}")
        except ValidationError as err:
            print(f"  {value!r:>20} -> rejected: {err.errors()[0]['msg'].removeprefix('Value error, ')}")


def show_retries() -> None:
    print("\n== a model that needs three tries ==")
    transport = ScriptedTransport(REPLIES)
    client = ChatClient("ollama", model="scripted", transport=transport)
    result = scan_deals(client, FEED, limit=3, retries=2)
    for number, call in enumerate(transport.calls[1:], 2):
        print(f"\nwhat the model was told before try {number}:\n{call['messages'][-1]['content']}")
    print(f"\naccepted after {result.retries} retries:")
    for item in result.value.deals:
        print(f"  ${item.price:>8,.2f}  {item.title}  ({item.url})")


def show_giving_up() -> None:
    print("\n== a model that never complies ==")
    client = ChatClient("ollama", model="scripted", transport=ScriptedTransport(["I cannot help with that."] * 3))
    try:
        scan_deals(client, FEED, retries=2)
    except StructuredOutputError as err:
        print(f"{err}\nreplies kept: {[a.reply for a in err.attempts]}")


if __name__ == "__main__":
    show_values()
    show_retries()
    show_giving_up()
