"""Tool calling. Usage: python demo.py [question provider[:model]]

No arguments: offline. A scripted fake model asks for two tools in one reply, then sends a bad argument,
reads the error and corrects itself. The tools really run; only the model's side is scripted.
With a question and a model: use a real model that supports tools (keys come from OPENAI_API_KEY,
OPENROUTER_API_KEY or GEMINI_API_KEY; ollama needs a local server).
"""

import json
import sys
from datetime import date
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.llm.client import ChatClient, LLMError
from genai30.tools.registry import ToolRegistry, fake_tool_transport, run_tools, tool_call

METRES = {"m": 1.0, "km": 1000.0, "mi": 1609.344, "ft": 0.3048}
Unit = Literal["m", "km", "mi", "ft"]
registry = ToolRegistry()


@registry.register
def convert_length(value: float, from_unit: Unit, to_unit: Unit) -> float:
    """Convert a length from one unit to another.

    Args:
        value: The length to convert.
        from_unit: The unit the value is in.
        to_unit: The unit wanted.
    """
    return round(value * METRES[from_unit] / METRES[to_unit], 4)


@registry.register
def days_between(start: str, end: str) -> int:
    """Count the days from one date to another.

    Args:
        start: First date, as YYYY-MM-DD.
        end: Second date, as YYYY-MM-DD.
    """
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def scripted_model():
    return fake_tool_transport(
        [
            tool_call("convert_length", {"value": 10, "from_unit": "km", "to_unit": "mi"}, "call_1"),
            tool_call("days_between", {"start": "2026-11-28", "end": "2026-12-27"}, "call_2"),
        ],
        [tool_call("convert_length", {"value": 100, "from_unit": "feet", "to_unit": "m"}, "call_3")],
        [tool_call("convert_length", {"value": 100, "from_unit": "ft", "to_unit": "m"}, "call_4")],
        "10 km is about 6.21 miles, 100 ft is 30.48 m, and the two dates are 29 days apart.",
    )


def main(argv):
    if len(argv) not in (0, 2):
        print(__doc__, file=sys.stderr)
        return 2
    question = argv[0] if argv else "How far is 10 km in miles and 100 feet in metres? How long is 28 Nov to 27 Dec 2026?"
    try:
        if argv:
            provider, _, model = argv[1].partition(":")
            client = ChatClient(provider, model=model or None)
        else:
            client = ChatClient("ollama", model="offline-script", transport=scripted_model())
            print("schema of the first tool:")
            print(json.dumps(registry.schemas()[0], indent=2), "\n")
        print(f"user: {question}")
        run = run_tools(client, [{"role": "user", "content": question}], registry)
    except LLMError as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1
    for call in run.calls:
        print(f"  tool {'ok ' if call.ok else 'ERR'} {call.name}({call.arguments}) -> {call.result}")
    print(f"assistant: {run.answer}\n({run.rounds} model requests, {len(run.calls)} tool calls)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
