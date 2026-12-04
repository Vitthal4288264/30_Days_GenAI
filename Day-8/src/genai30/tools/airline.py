"""Day 8: airline assistant tools backed by SQLite, driven by the Day 7 tool loop.

The model chooses which tool to call, but its arguments are untrusted. The database enforces the rules, and
booking, the one tool that changes data, needs a yes from an ``approve`` callback the model cannot answer.
"""

from __future__ import annotations

import secrets
import sqlite3
from typing import Callable, Sequence

from ..llm.client import ChatClient
from .registry import ToolRegistry, ToolRun, run_tools

CURRENCY, MAX_SEATS = "USD", 9
SCHEMA = """
CREATE TABLE IF NOT EXISTS flights (
    code TEXT PRIMARY KEY COLLATE NOCASE, origin TEXT NOT NULL COLLATE NOCASE,
    destination TEXT NOT NULL COLLATE NOCASE, departs TEXT NOT NULL,
    fare INTEGER NOT NULL CHECK (fare > 0), seats_left INTEGER NOT NULL CHECK (seats_left >= 0));
CREATE TABLE IF NOT EXISTS bookings (
    reference TEXT PRIMARY KEY COLLATE NOCASE, flight TEXT NOT NULL COLLATE NOCASE REFERENCES flights (code),
    passenger TEXT NOT NULL COLLATE NOCASE, seats INTEGER NOT NULL CHECK (seats > 0), total INTEGER NOT NULL,
    UNIQUE (flight, passenger));  -- a model that repeats a call cannot book the same person twice
"""
SAMPLE_FLIGHTS = [  # code, origin, destination, departs, fare, seats_left (all invented)
    ("GA101", "Bangalore", "Delhi", "06:15", 90, 12),
    ("GA103", "Bangalore", "Delhi", "18:40", 70, 2),
    ("GA201", "Bangalore", "Singapore", "23:05", 210, 20),
    ("GA301", "Delhi", "Oslo", "13:30", 540, 5),
]
SYSTEM_PROMPT = (
    "You are the booking assistant of a small airline. Get every fare, seat count and booking from the tools and "
    "never make them up. Look up flights before booking. Book only when the customer clearly asks, "
    "quote the reference exactly as a tool returned it, and if a tool returns an error, say what went wrong."
)
Approve = Callable[[dict], bool]  # (the booking about to be saved) -> did the user say yes?


class AirlineError(ValueError):
    """A request the airline refuses. The tool loop sends the message back to the model."""


class AirlineDesk:
    """The tools of one assistant over one SQLite database. Without an ``approve`` callback it is read-only."""

    def __init__(
        self, path: str = ":memory:", approve: Approve | None = None,
        new_reference: Callable[[], str] = lambda: "BK-" + secrets.token_hex(4).upper(),
    ) -> None:
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self.approve, self.new_reference = approve or (lambda booking: False), new_reference

    def add_flights(self, rows: Sequence[tuple] = SAMPLE_FLIGHTS) -> None:
        """Insert flights; codes that already exist are left alone, so seeding twice cannot reset seats."""
        with self.db:
            self.db.executemany("INSERT INTO flights VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (code) DO NOTHING", rows)

    # --- tools: the signature and docstring of each one become its schema ------------------------------------

    def find_flights(self, origin: str, destination: str) -> dict:
        """Look up flights on a route, cheapest first, with the fare per seat and the seats left.

        Args:
            origin: City the customer flies from.
            destination: City the customer flies to.
        """
        found = self.db.execute(
            "SELECT * FROM flights WHERE origin = ? AND destination = ? ORDER BY fare, departs",
            (origin.strip(), destination.strip()),
        ).fetchall()
        if found:
            return {"currency": CURRENCY, "flights": [dict(row) for row in found]}
        served = self.db.execute(
            "SELECT DISTINCT destination FROM flights WHERE origin = ? ORDER BY destination", (origin.strip(),)
        )
        return {"currency": CURRENCY, "flights": [], "destinations_from_origin": [row[0] for row in served]}

    def book_flight(self, flight: str, passenger: str, seats: int = 1) -> dict:
        """Book seats on one flight for a passenger. The user is asked to approve before anything is saved.

        Args:
            flight: Flight code returned by find_flights.
            passenger: Full name of the passenger.
            seats: Number of seats, 1 to 9.
        """
        name = " ".join(passenger.split())
        if not 1 <= len(name) <= 80:
            raise AirlineError("passenger name must be 1 to 80 characters")
        if not 1 <= seats <= MAX_SEATS:
            raise AirlineError(f"seats must be between 1 and {MAX_SEATS}")
        row = self.db.execute("SELECT * FROM flights WHERE code = ?", (flight.strip(),)).fetchone()
        if row is None:
            raise AirlineError(f"unknown flight '{flight}'")
        if row["seats_left"] < seats:
            raise AirlineError(f"only {row['seats_left']} seats left on {row['code']}")
        if self.db.execute("SELECT 1 FROM bookings WHERE flight = ? AND passenger = ?", (row["code"], name)).fetchone():
            raise AirlineError(f"{name} already has a booking on {row['code']}")
        quote = {"flight": row["code"], "passenger": name, "seats": seats, "total": row["fare"] * seats,
                 "currency": CURRENCY}
        if self.approve(dict(quote)) is not True:
            raise AirlineError("the user did not approve this booking; nothing was changed")
        reference = self.new_reference()
        with self.db:  # one transaction: the seats and the booking are saved together or not at all
            taken = self.db.execute(
                "UPDATE flights SET seats_left = seats_left - ? WHERE code = ? AND fare = ? AND seats_left >= ?",
                (seats, row["code"], row["fare"], seats),
            )
            if taken.rowcount != 1:
                raise AirlineError("the fare or seat count changed, look the flight up again")
            self.db.execute(
                "INSERT INTO bookings (reference, flight, passenger, seats, total) VALUES (?, ?, ?, ?, ?)",
                (reference, row["code"], name, seats, quote["total"]),
            )
        return {"reference": reference, **quote}

    def get_booking(self, reference: str, passenger: str) -> dict:
        """Show one booking. Both the reference and the passenger name must match.

        Args:
            reference: Booking reference, such as BK-1A2B3C4D.
            passenger: Full name on the booking.
        """
        row = self.db.execute(
            "SELECT * FROM bookings WHERE reference = ? AND passenger = ?",
            (reference.strip(), " ".join(passenger.split())),
        ).fetchone()
        if row is None:  # same answer for a wrong name and a wrong reference, so neither can be probed
            raise AirlineError("no booking matches that reference and passenger name")
        return {**dict(row), "currency": CURRENCY}

    def registry(self) -> ToolRegistry:
        return ToolRegistry(self.find_flights, self.book_flight, self.get_booking)


def ask_airline(
    client: ChatClient, desk: AirlineDesk, question: str, history: Sequence[dict] = (), max_rounds: int = 6,
    **options: object,
) -> ToolRun:
    """One customer turn. Pass the previous ``run.messages`` as ``history`` to continue the conversation."""
    messages = list(history) or [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.append({"role": "user", "content": question})
    return run_tools(client, messages, desk.registry(), max_rounds=max_rounds, **options)
