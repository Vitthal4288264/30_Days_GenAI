import json
import sqlite3
from itertools import count

import pytest

from genai30.llm.client import ChatClient
from genai30.tools import (
    SAMPLE_FLIGHTS,
    SYSTEM_PROMPT,
    AirlineDesk,
    AirlineError,
    ask_airline,
    fake_tool_transport,
    tool_call,
)


def make_desk(path=":memory:", approve=lambda booking: True):
    numbers = count(1)
    desk = AirlineDesk(path, approve=approve, new_reference=lambda: f"BK-{next(numbers)}")
    desk.add_flights()
    return desk


def seats_left(desk, code="GA103"):
    return desk.db.execute("SELECT seats_left FROM flights WHERE code = ?", (code,)).fetchone()[0]


def bookings(desk):
    return [dict(row) for row in desk.db.execute("SELECT * FROM bookings ORDER BY reference")]


# --- price lookup ----------------------------------------------------------------------------------------------


def test_flights_come_back_cheapest_first_with_fare_and_seats():
    result = make_desk().find_flights("Bangalore", "Delhi")
    assert result["currency"] == "USD"
    assert [(f["code"], f["fare"], f["seats_left"]) for f in result["flights"]] == [("GA103", 70, 2), ("GA101", 90, 12)]


def test_city_names_ignore_case_and_outer_spaces():
    assert len(make_desk().find_flights("  bangalore ", "DELHI")["flights"]) == 2


def test_an_unserved_route_lists_where_the_airline_does_fly():
    result = make_desk().find_flights("Bangalore", "Oslo")
    assert result["flights"] == [] and result["destinations_from_origin"] == ["Delhi", "Singapore"]


def test_an_unknown_origin_has_no_destinations():
    assert make_desk().find_flights("Atlantis", "Delhi")["destinations_from_origin"] == []


# --- booking ---------------------------------------------------------------------------------------------------


def test_booking_saves_the_record_and_takes_the_seats():
    desk = make_desk()
    booked = desk.book_flight("ga103", "  Asha   Rao ", seats=2)
    assert booked == {"reference": "BK-1", "flight": "GA103", "passenger": "Asha Rao", "seats": 2, "total": 140,
                      "currency": "USD"}
    assert seats_left(desk) == 0
    assert bookings(desk) == [{"reference": "BK-1", "flight": "GA103", "passenger": "Asha Rao", "seats": 2,
                               "total": 140}]


def test_the_user_is_shown_exactly_what_will_be_saved():
    shown = []
    desk = make_desk(approve=lambda booking: shown.append(booking) or True)
    desk.book_flight("GA101", "Asha Rao", 3)
    assert shown == [{"flight": "GA101", "passenger": "Asha Rao", "seats": 3, "total": 270, "currency": "USD"}]


def test_changing_the_shown_copy_does_not_change_the_booking():
    def tamper(booking):
        booking.update(total=0, seats=9)
        return True

    desk = make_desk(approve=tamper)
    assert desk.book_flight("GA101", "Asha Rao")["total"] == 90
    assert seats_left(desk, "GA101") == 11


@pytest.mark.parametrize("answer", [False, None, "no", 1])
def test_only_a_real_yes_books(answer):
    desk = make_desk(approve=lambda booking: answer)
    with pytest.raises(AirlineError, match="did not approve"):
        desk.book_flight("GA103", "Asha Rao")
    assert bookings(desk) == [] and seats_left(desk) == 2


def test_a_desk_without_an_approve_callback_is_read_only():
    desk = AirlineDesk()
    desk.add_flights()
    assert desk.find_flights("Delhi", "Oslo")["flights"]
    with pytest.raises(AirlineError, match="did not approve"):
        desk.book_flight("GA301", "Asha Rao")
    assert bookings(desk) == []


@pytest.mark.parametrize(
    ("flight", "passenger", "seats", "message"),
    [
        ("GA999", "Asha Rao", 1, "unknown flight"),
        ("GA103", "   ", 1, "passenger name"),
        ("GA103", "x" * 81, 1, "passenger name"),
        ("GA103", "Asha Rao", 0, "between 1 and 9"),
        ("GA103", "Asha Rao", -2, "between 1 and 9"),
        ("GA201", "Asha Rao", 10, "between 1 and 9"),
        ("GA103", "Asha Rao", 3, "only 2 seats left"),
    ],
)
def test_impossible_bookings_are_refused_before_asking_the_user(flight, passenger, seats, message):
    asked = []
    desk = make_desk(approve=lambda booking: asked.append(booking) or True)
    with pytest.raises(AirlineError, match=message):
        desk.book_flight(flight, passenger, seats)
    assert asked == [] and bookings(desk) == [] and seats_left(desk) == 2


def test_the_same_passenger_cannot_be_booked_twice_on_a_flight():
    desk = make_desk()
    desk.book_flight("GA103", "Asha Rao")
    with pytest.raises(AirlineError, match="already has a booking"):
        desk.book_flight("GA103", "asha rao")
    assert len(bookings(desk)) == 1 and seats_left(desk) == 1
    desk.book_flight("GA101", "Asha Rao")  # another flight is fine
    assert len(bookings(desk)) == 2


@pytest.mark.parametrize("change", ["fare = 500", "seats_left = 0"])
def test_a_change_while_the_user_is_deciding_cancels_the_booking(change):
    def approve_late(booking):
        with desk.db:
            desk.db.execute(f"UPDATE flights SET {change} WHERE code = 'GA103'")
        return True

    desk = make_desk(approve=approve_late)
    with pytest.raises(AirlineError, match="changed"):
        desk.book_flight("GA103", "Asha Rao")
    assert bookings(desk) == []


def test_the_database_rolls_back_the_seats_if_a_second_session_booked_first(tmp_path):
    path = str(tmp_path / "air.db")
    other = make_desk(path)

    def approve_late(booking):
        other.book_flight("GA103", "Asha Rao")
        return True

    desk = AirlineDesk(path, approve=approve_late, new_reference=lambda: "BK-LATE")
    with pytest.raises(sqlite3.IntegrityError):
        desk.book_flight("GA103", "Asha Rao")
    assert len(bookings(desk)) == 1 and seats_left(desk) == 1
    desk.db.close()
    other.db.close()


def test_sql_in_arguments_is_stored_as_plain_text():
    desk = make_desk()
    attack = "x'); DROP TABLE bookings; --"
    assert desk.find_flights("Bangalore' OR '1'='1", "Delhi")["flights"] == []
    assert desk.book_flight("GA101", attack)["passenger"] == attack
    assert bookings(desk)[0]["passenger"] == attack


# --- reading bookings and persistence --------------------------------------------------------------------------


def test_a_booking_needs_both_the_reference_and_the_name():
    desk = make_desk()
    desk.book_flight("GA103", "Asha Rao")
    assert desk.get_booking(" bk-1 ", "ASHA  RAO")["total"] == 70
    messages = set()
    for reference, name in [("BK-1", "Someone Else"), ("BK-9", "Asha Rao")]:
        with pytest.raises(AirlineError) as caught:
            desk.get_booking(reference, name)
        messages.add(str(caught.value))
    assert len(messages) == 1


def test_bookings_survive_reopening_and_reseeding_keeps_seat_counts(tmp_path):
    path = str(tmp_path / "air.db")
    first = make_desk(path)
    first.book_flight("GA103", "Asha Rao", 2)
    first.db.close()
    again = make_desk(path)  # seeds a second time
    assert seats_left(again) == 0
    assert again.get_booking("BK-1", "Asha Rao")["seats"] == 2
    assert again.db.execute("SELECT COUNT(*) FROM flights").fetchone()[0] == len(SAMPLE_FLIGHTS)
    again.db.close()


def test_default_references_are_random():
    desk = AirlineDesk(approve=lambda booking: True)
    desk.add_flights()
    first, second = desk.book_flight("GA101", "A")["reference"], desk.book_flight("GA101", "B")["reference"]
    assert first != second and first.startswith("BK-") and len(first) == 11


# --- through the tool loop -------------------------------------------------------------------------------------


def client_for(transport):
    return ChatClient("ollama", model="test-model", transport=transport)


def test_the_registry_describes_three_tools():
    specs = {s["function"]["name"]: s["function"]["parameters"] for s in make_desk().registry().schemas()}
    assert sorted(specs) == ["book_flight", "find_flights", "get_booking"]
    assert specs["book_flight"]["required"] == ["flight", "passenger"]
    assert specs["book_flight"]["properties"]["seats"]["type"] == "integer"
    assert specs["find_flights"]["required"] == ["origin", "destination"]


def test_a_look_up_then_book_workflow():
    transport = fake_tool_transport(
        [tool_call("find_flights", {"origin": "Bangalore", "destination": "Delhi"}, "c1")],
        [tool_call("book_flight", {"flight": "GA103", "passenger": "Asha Rao"}, "c2")],
        "Booked: BK-1.",
    )
    desk = make_desk()
    run = ask_airline(client_for(transport), desk, "Book Asha Rao on the cheapest flight to Delhi")
    assert run.answer == "Booked: BK-1." and [c.ok for c in run.calls] == [True, True]
    assert transport.seen[0]["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert json.loads(transport.seen[2]["messages"][-1]["content"])["reference"] == "BK-1"
    assert seats_left(desk) == 1


def test_a_refusal_reaches_the_model_as_error_text():
    transport = fake_tool_transport(
        [tool_call("book_flight", {"flight": "GA103", "passenger": "Asha Rao"}, "c1")], "I did not book it."
    )
    run = ask_airline(client_for(transport), make_desk(approve=lambda booking: False), "book it")
    assert not run.calls[0].ok and "did not approve" in json.loads(run.calls[0].result)["error"]


def test_a_wrongly_typed_seat_count_never_reaches_the_database():
    desk = make_desk()
    ok, result = desk.registry().execute("book_flight", {"flight": "GA103", "passenger": "A", "seats": "2"})
    assert not ok and "seats must be of type integer" in result
    assert bookings(desk) == []


def test_history_continues_the_conversation_with_one_system_prompt():
    transport = fake_tool_transport("Two flights.", "The cheaper one is GA103.")
    desk, client = make_desk(), client_for(transport)
    first = ask_airline(client, desk, "What flies to Delhi?")
    ask_airline(client, desk, "Which is cheaper?", history=first.messages, temperature=0)
    sent = transport.seen[1]
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "user"]
    assert sent["temperature"] == 0
