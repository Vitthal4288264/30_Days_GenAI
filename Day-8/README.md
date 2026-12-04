# Day 8: Airline assistant tools with SQLite

A self-contained snapshot: everything from Day 7 (the client, summarizer, token estimator, streaming client, brochure generator, arena, chat UI and tool registry) carried forward, plus the new airline module in `genai30/tools`. It builds on the Day 7 tool loop. Nothing here needs `pip install`.

## What was built

- `src/genai30/tools/airline.py` (147 lines, standard library only)
  - `AirlineDesk`: flights and bookings in SQLite, with the tools `find_flights`, `book_flight` and `get_booking`
  - booking needs a yes from an `approve` callback, runs in one transaction, and cannot be repeated for the same passenger and flight
  - `ask_airline`: one customer turn through the Day 7 loop, with optional history
- `src/genai30/tools/__init__.py` also exports the new names

## How to run

```bash
# from the repository root
pytest Day-8          # 225 tests: 193 carried forward from Days 1-7, 32 new (one Day 6 test skips without Gradio), all offline

# offline demo: price lookup, an approved booking, then a repeated booking that is refused
python Day-8/demo.py

# a real model that supports tools; you approve each booking with y
python Day-8/demo.py ollama:llama3.2
```

## What I learned

- Enforce rules in code and the database; the prompt only guides the model.
- Ask the user before any tool changes data, then re-check price and seats when writing.
- Make actions that must happen once fail on a repeat.

More detail: [days/day08_airline_assistant/README.md](../days/day08_airline_assistant/README.md)
