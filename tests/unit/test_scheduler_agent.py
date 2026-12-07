import asyncio
import json

import pytest

from app.ai.agents.scheduler.agent import SchedulerAgent, SchedulerReply, resolve_doctors
from app.ai.agents.scheduler.extraction import SchedulerExtractor, _first_json_object, quick_extract
from app.ai.agents.scheduler.state import SchedulerState
from app.ai.llm.errors import LLMRequestFailedError
from tests.support.llm import ScriptedLLM
from tests.support.scheduling import DOCTORS, OTHER_PATIENT, PATIENT, TZ, at, make_service


def js(**values) -> str:
    return json.dumps(values)


class Conversation:
    """Drives the agent like the chat service: state carried between turns."""

    def __init__(self, *llm_outputs, now=None) -> None:
        kwargs = {"now": now} if now else {}
        self.service, self.repo = make_service(**kwargs)
        self.llm = ScriptedLLM(*llm_outputs)
        self.agent = SchedulerAgent(self.service, SchedulerExtractor(self.llm))
        self.state = SchedulerState()

    def say(self, message: str, patient=PATIENT) -> SchedulerReply:
        reply = asyncio.run(self.agent.respond(message, patient, self.state))
        self.state = reply.state
        return reply

    def mine(self, patient=PATIENT):
        return asyncio.run(self.service.upcoming_appointments(patient))


# --- full flows --------------------------------------------------------------

def test_full_booking_flow_uses_one_llm_call_and_real_slots() -> None:
    c = Conversation(js(intent="book", doctor="Cardiology", date="2026-12-09"))

    offer = c.say("I want to book a cardiologist on Wednesday")
    assert offer.outcome == "in_progress" and c.state.step == "slot"
    assert "Available times with Dr. Sana Iqbal" in offer.text
    assert "1. Wed 9 Dec, 9:00 AM" in offer.text and "2. Wed 9 Dec, 9:30 AM" in offer.text

    assert c.say("2").text.startswith("In a few words")  # number: no LLM call
    confirm = c.say("Routine check-up")
    assert "Please confirm" in confirm.text and "Wed 9 Dec, 9:30 AM" in confirm.text
    assert c.mine() == []  # nothing booked before "yes"

    booked = c.say("yes")
    assert booked.outcome == "booked"
    assert booked.appointment.reference in booked.text
    assert booked.appointment.starts_at == at(9, 9, 30)
    assert not c.state.active
    assert len(c.llm.calls) == 1
    assert c.llm.calls[0][0] == "fast"


def test_no_means_nothing_is_booked() -> None:
    c = Conversation(js(intent="book", doctor="Dr. Sana", date="2026-12-09", time="14:30"))
    assert c.say("Book Dr Sana Wednesday 2:30pm").text.startswith("In a few words")  # exact slot found
    c.say("Follow-up")
    declined = c.say("no")
    assert "nothing was changed" in declined.text and c.state.step == "slot"
    assert c.mine() == []


def test_requested_time_that_is_not_free_offers_real_alternatives() -> None:
    c = Conversation(js(intent="book", doctor="Cardiology", date="2026-12-09", time="13:00"))  # lunch
    reply = c.say("cardiologist wednesday at 1pm")
    assert c.state.step == "slot" and "1. Wed 9 Dec, 9:00 AM" in reply.text


def test_ambiguous_department_asks_to_pick_a_doctor() -> None:
    c = Conversation(js(intent="book", doctor="General Medicine"))
    reply = c.say("I need a general physician")
    assert "more than one doctor" in reply.text
    assert "1. Dr. Ahmed Raza (General Medicine)" in reply.text
    offer = c.say("2")
    assert "Dr. Shahriyar Ali" in offer.text and c.state.step == "slot"


def test_slot_taken_before_confirmation_is_handled_honestly() -> None:
    c = Conversation(js(intent="book", doctor="Cardiology", date="2026-12-09"))
    c.say("cardiology wednesday")
    c.say("1")
    c.say("check-up")
    asyncio.run(c.service.book(OTHER_PATIENT, "doc-cardio", at(9, 9), "x"))  # someone else wins
    reply = c.say("yes")
    assert reply.outcome == "in_progress" and "was just taken" in reply.text
    assert "Wed 9 Dec, 9:00 AM" not in reply.text
    assert c.mine() == []


def test_cancel_flow_with_confirmation() -> None:
    c = Conversation(js(intent="cancel"))
    asyncio.run(c.service.book(PATIENT, "doc-cardio", at(9, 10), "Check-up"))
    asyncio.run(c.service.book(OTHER_PATIENT, "doc-cardio", at(9, 11), "Not mine"))
    ask = c.say("Please cancel my appointment")
    assert "Cancel this appointment?" in ask.text and "Wed 9 Dec, 10:00 AM" in ask.text
    done = c.say("haan")
    assert done.outcome == "cancelled" and done.language == "en"
    assert c.mine() == []
    assert len(c.mine(OTHER_PATIENT)) == 1  # untouched


def test_cancel_no_keeps_appointment() -> None:
    c = Conversation(js(intent="cancel"))
    asyncio.run(c.service.book(PATIENT, "doc-cardio", at(9, 10), "Check-up"))
    c.say("cancel my appointment")
    assert c.say("no").text.startswith("Okay, your appointment is kept")
    assert len(c.mine()) == 1


def test_cancel_with_several_appointments_asks_which_and_lists_only_own() -> None:
    c = Conversation(js(intent="cancel"))
    asyncio.run(c.service.book(PATIENT, "doc-cardio", at(9, 10), "a"))
    asyncio.run(c.service.book(PATIENT, "doc-gp-1", at(8, 9), "b"))
    asyncio.run(c.service.book(OTHER_PATIENT, "doc-cardio", at(9, 11), "not mine"))
    ask = c.say("cancel my appointment")
    assert "Which appointment?" in ask.text
    assert ask.text.count("\n") == 2  # header + 2 own appointments
    c.say("2")
    assert c.say("yes").appointment.doctor_id == "doc-cardio"


def test_cancel_when_none_booked() -> None:
    c = Conversation(js(intent="cancel"))
    reply = c.say("cancel my appointment")
    assert reply.text == "You have no upcoming appointments." and not c.state.active


def test_reschedule_flow_keeps_reference_and_old_slot_until_confirmed() -> None:
    c = Conversation(js(intent="reschedule", date="2026-12-11"))
    original = asyncio.run(c.service.book(PATIENT, "doc-cardio", at(9, 10), "Check-up")).appointment
    offer = c.say("move my appointment to Friday")
    assert "1. Fri 11 Dec, 9:00 AM" in offer.text
    confirm = c.say("1")
    assert "From: Dr. Sana Iqbal, Wed 9 Dec, 10:00 AM" in confirm.text and "To: Fri 11 Dec, 9:00 AM" in confirm.text
    assert c.repo.appointments[original.id].status == "booked"
    moved = c.say("yes")
    assert moved.outcome == "rescheduled" and moved.appointment.reference == original.reference
    assert [a.starts_at for a in c.mine()] == [at(11, 9)]


def test_view_lists_own_appointments() -> None:
    c = Conversation(js(intent="view"))
    booked = asyncio.run(c.service.book(PATIENT, "doc-cardio", at(9, 10), "a")).appointment
    reply = c.say("show my appointments")
    assert reply.outcome == "listed" and booked.reference in reply.text


# --- routing, interruptions, failures ------------------------------------------

def test_non_scheduling_message_is_declined() -> None:
    c = Conversation(js(intent="other"))
    reply = c.say("What is your cancellation policy for appointments?")
    assert reply.outcome == "not_scheduling" and not c.state.active


def test_side_question_mid_flow_keeps_the_booking_state() -> None:
    c = Conversation(js(intent="book", doctor="Cardiology", date="2026-12-09"), js(intent="other"))
    c.say("cardiology wednesday")
    before = c.state
    reply = c.say("how much is the consultation fee?")
    assert reply.outcome == "not_scheduling" and reply.state == before


def test_other_intent_hands_back_even_when_a_doctor_is_named() -> None:
    c = Conversation(js(intent="book", doctor="Cardiology", date="2026-12-09"),
                     js(intent="other", doctor="Dental Care"))
    c.say("cardiology wednesday")
    before = c.state
    reply = c.say("does the dentist speak Urdu")
    assert reply.outcome == "not_scheduling" and reply.state == before


def test_stop_resets_without_llm_call() -> None:
    c = Conversation(js(intent="book", doctor="Cardiology", date="2026-12-09"))
    c.say("cardiology wednesday")
    reply = c.say("stop")
    assert reply.outcome == "stopped" and not c.state.active
    assert len(c.llm.calls) == 1


def test_repeated_unclear_replies_end_the_flow_safely() -> None:
    c = Conversation(js(intent="book", doctor="Cardiology", date="2026-12-09"))
    c.say("cardiology wednesday")
    assert "Please reply with one of the numbers" in c.say("99").text
    c.say("42")
    reply = c.say("77")
    assert reply.outcome == "stopped" and "nothing was changed" in reply.text
    assert c.mine() == []


def test_llm_outage_without_flow_is_reported_not_guessed() -> None:
    c = Conversation(LLMRequestFailedError("fast", ["down"]))
    assert c.say("book an appointment").outcome == "unavailable"


def test_roman_urdu_gets_roman_urdu_templates() -> None:
    c = Conversation(js(intent="book", doctor="Cardiology", date="2026-12-08"))
    reply = c.say("kal dil ke doctor ka appointment chahiye")
    assert reply.language == "roman_ur"
    assert "ka koi waqt khaali nahi" in reply.text  # Tuesday: cardiologist not working
    assert "Number likhein" in reply.text


def test_short_replies_keep_the_conversation_language() -> None:
    c = Conversation(js(intent="book", doctor="Cardiology", date="2026-12-09"))
    c.say("Wednesday ko dil ke doctor ka appointment chahiye")
    reply = c.say("2")
    assert reply.language == "roman_ur" and reply.text.startswith("Mukhtasar batayein")


def test_urdu_confirmation_words_work_without_llm() -> None:
    c = Conversation(js(intent="cancel"))
    asyncio.run(c.service.book(PATIENT, "doc-cardio", at(9, 10), "a"))
    c.say("میری اپوائنٹمنٹ منسوخ کریں")
    assert c.say("جی").outcome == "cancelled"
    assert len(c.llm.calls) == 1


# --- extraction & helpers -------------------------------------------------------

def test_quick_extract_handles_short_replies() -> None:
    slot_step = SchedulerState(flow="book", step="slot")
    assert quick_extract("2", slot_step).choice == 2
    assert quick_extract("No. 3", slot_step).choice == 3
    assert quick_extract("haan", SchedulerState(flow="book", step="confirm")).confirm is True
    assert quick_extract("nahi", SchedulerState(flow="book", step="confirm")).confirm is False
    assert quick_extract("rehne do", slot_step).stop
    assert quick_extract("book me with a dentist", SchedulerState()) is None  # needs the LLM


def test_invalid_llm_fields_are_dropped_not_trusted() -> None:
    c = Conversation('Sure! {"intent": "book", "doctor": "Cardiology", "choice": 0, "date": "next week"}')
    reply = c.say("cardiologist please")
    assert c.state.doctor_id == "doc-cardio" and c.state.step == "slot"
    assert reply.outcome == "in_progress"


def test_json_is_found_inside_extra_text() -> None:
    assert _first_json_object('```json\n{"intent": "view"}\n```') == {"intent": "view"}
    assert _first_json_object("no json here") is None
    assert _first_json_object('{"intent": "book", "doctor": "Cardiology"') == {"intent": "book", "doctor": "Cardiology"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Cardiology", ["doc-cardio"]),
        ("heart doctor", ["doc-cardio"]),
        ("skin", ["doc-derm"]),
        ("Dr. Ahmed", ["doc-gp-1"]),
        ("General Medicine", ["doc-gp-1", "doc-gp-2"]),
        ("astrologer", []),
    ],
)
def test_resolve_doctors(text: str, expected: list[str]) -> None:
    assert [d.id for d in resolve_doctors(text, DOCTORS)] == expected


def test_times_are_shown_in_clinic_timezone() -> None:
    c = Conversation(js(intent="book", doctor="Cardiology", date="2026-12-09"))
    c.say("cardiology wednesday")
    assert c.state.offered_slots[0].astimezone(TZ).hour == 9
