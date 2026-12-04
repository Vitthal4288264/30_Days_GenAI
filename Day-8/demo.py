"""Airline assistant. Usage: python demo.py [provider[:model]]

No arguments: offline. A scripted fake model looks up a route, books a seat (the approval question is answered
yes for you), then repeats the booking and is refused. The tools and the SQLite database are real; only
the model's side is scripted.
With a provider: chat with a real model that supports tools; bookings are saved only if you type y.
Keys come from OPENAI_API_KEY, OPENROUTER_API_KEY or GEMINI_API_KEY; ollama needs a local server.
The database is in memory, so nothing is left behind.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.llm.client import ChatClient, LLMError
from genai30.tools.airline import AirlineDesk, ask_airline
from genai30.tools.registry import fake_tool_transport, tool_call


def scripted_model():
    book = {"flight": "GA103", "passenger": "Asha Rao"}
    return fake_tool_transport(
        [tool_call("find_flights", {"origin": "Bangalore", "destination": "Delhi"}, "call_1")],
        "The cheapest is GA103 at 18:40 for USD 70, with 2 seats left. Shall I book it?",
        [tool_call("book_flight", book, "call_2")],
        "Booked. Your reference is BK-DEMO0001.",
        [tool_call("book_flight", book, "call_3")],
        "You already have a seat on GA103, so I did not book a second one.",
    )


def ask_user(booking):
    try:
        reply = input(f"  save this booking? {booking} [y/N] ")
    except EOFError:
        return False
    return reply.strip().lower() == "y"


def say_yes(booking):
    print(f"  approval asked for: {booking} -> yes (scripted)")
    return True


def show(run):
    for call in run.calls:
        print(f"  tool {'ok ' if call.ok else 'ERR'} {call.name}({call.arguments}) -> {call.result}")
    print(f"assistant: {run.answer}\n")


def main(argv):
    if len(argv) > 1:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        if argv:
            provider, _, model = argv[0].partition(":")
            client = ChatClient(provider, model=model or None)
            desk = AirlineDesk(approve=ask_user)
        else:
            client = ChatClient("ollama", model="offline-script", transport=scripted_model())
            desk = AirlineDesk(approve=say_yes, new_reference=lambda: "BK-DEMO0001")
        desk.add_flights()
        questions = iter(["What is the cheapest flight from Bangalore to Delhi?", "Yes, book it for Asha Rao.",
                          "Book it for Asha Rao once more."])
        history = []
        while True:
            if argv:
                try:
                    question = input("you (empty to quit): ").strip()
                except EOFError:
                    question = ""
            else:
                question = next(questions, "")
                if question:
                    print(f"user: {question}")
            if not question:
                return 0
            run = ask_airline(client, desk, question, history=history)
            history = run.messages
            show(run)
    except LLMError as err:
        print(f"failed: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
