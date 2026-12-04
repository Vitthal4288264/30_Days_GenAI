# Day 8: Airline assistant tools with SQLite

**Course link:** Week 2, Days 4-5 (tools backed by a database, multi-tool workflows).

## What I built

One module, `src/genai30/tools/airline.py` (147 lines, standard library only), on top of the Day 7 `ToolRegistry` and `run_tools`.

- `AirlineDesk(path=":memory:", approve=None)` owns a SQLite database with `flights` and `bookings` tables. `add_flights()` seeds a few invented flights and can be run again without resetting seat counts.
- Three tools, described to the model from their signatures and docstrings:
  - `find_flights(origin, destination)`: price lookup, cheapest first, with seats left. For a route that is not served it lists where the airline does fly from that city.
  - `book_flight(flight, passenger, seats=1)`: the only tool that changes data.
  - `get_booking(reference, passenger)`: needs both values to match, and gives the same error for a wrong name and a wrong reference.
- The rules live in code and the database, not in the prompt:
  - Queries are parameterised.
  - Nothing is saved unless the `approve` callback returns `True`. Without a callback the desk is read-only.
  - Taking the seats and saving the booking happen in one transaction, which also checks that the fare and seats did not change while the user was deciding.
  - A unique constraint stops the same passenger being booked twice on a flight, for example when a model repeats a call.
- `ask_airline(client, desk, question, history=())` runs one customer turn. Pass `run.messages` back as `history` to continue.

32 new tests, all offline.

## Try it

```bash
pip install -e .[dev]
pytest tests/test_day08_airline_assistant.py

# offline: a scripted model looks up a route, books a seat, then tries to book it twice
python days/day08_airline_assistant/demo.py

# chat with a real model that supports tools; you approve each booking with y
python days/day08_airline_assistant/demo.py ollama:llama3.2
```

In code:

```python
from genai30.llm import ChatClient
from genai30.tools import AirlineDesk, ask_airline

desk = AirlineDesk("airline.db", approve=lambda booking: input(f"{booking} [y/N] ") == "y")
desk.add_flights()
run = ask_airline(ChatClient("ollama", model="llama3.2"), desk, "What is the cheapest flight from Bangalore to Delhi?")
print(run.answer, run.calls)
```

The tests and demo use the scripted model only; I did not run this day against a real model. A self-contained snapshot lives in [`Day-8/`](../../Day-8/README.md).

## What I learned

- A prompt can ask the model to behave, but only code can enforce it. Limits, approval and uniqueness belong outside the model.
- A tool with side effects needs a confirmation the model cannot supply on the user's behalf, and should show exactly what will be saved.
- Time passes while a person decides, so the write has to check the price and seats again.
- A model can repeat a call, so an action that must happen once needs a constraint that makes the repeat fail.
- Multi-tool workflows need no extra loop: the Day 7 dispatcher already feeds one result into the next request.
- Limits of this practice version: one currency, whole-number fares, no payment or cancellation, and a matching name plus reference is not real authentication.
