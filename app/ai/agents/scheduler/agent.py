"""Scheduler agent: a deterministic state machine around the scheduling service.

    book:       doctor -> slot (real availability) -> reason -> confirm -> book
    cancel:     pick appointment -> confirm -> cancel
    reschedule: pick appointment -> slot -> confirm -> reschedule (atomic)
    view:       list upcoming appointments

The LLM only extracts what the patient said (``extraction.py``). Every
decision, every availability check and every write happens here or in the
scheduling service; every reply comes from ``templates.py``. Nothing is
booked, cancelled or moved without an explicit "yes" to the exact summary
shown, and success is reported only from the service's result.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from app.ai.agents.scheduler import templates as tpl
from app.ai.agents.scheduler.extraction import Extraction, SchedulerExtractor
from app.ai.agents.scheduler.state import SchedulerState
from app.ai.language import Language, detect_language
from app.ai.scheduling.models import Appointment, DoctorSchedule, Slot
from app.ai.scheduling.service import SchedulingService

logger = logging.getLogger(__name__)

Outcome = Literal[
    "in_progress", "booked", "cancelled", "rescheduled", "listed",
    "stopped", "not_scheduling", "unavailable",
]

MAX_OPTIONS = 6
MAX_UNCLEAR_TURNS = 2

# plain words -> fragment of the department name
_SPECIALTY_WORDS = {
    "cardio": "cardio", "heart": "cardio", "dil": "cardio",
    "derma": "derma", "skin": "derma", "jild": "derma",
    "pediat": "pediat", "paediat": "pediat", "child": "pediat", "children": "pediat",
    "baby": "pediat", "kids": "pediat", "bacha": "pediat", "bachay": "pediat", "bachon": "pediat",
    "dent": "dental", "teeth": "dental", "tooth": "dental", "daant": "dental",
    "ent": "ent", "ear": "ent", "nose": "ent", "throat": "ent",
    "gyn": "women", "gynae": "women", "women": "women", "woman": "women",
    "general": "general", "gp": "general", "physician": "general", "family": "general",
}
_WORD = re.compile(r"[a-z]+")


class SchedulerReply(BaseModel):
    text: str
    outcome: Outcome
    language: Language
    state: SchedulerState
    appointment: Appointment | None = None


def resolve_doctors(text: str, doctors: list[DoctorSchedule]) -> list[DoctorSchedule]:
    words = [w for w in _WORD.findall(text.lower()) if w not in {"dr", "doctor", "sahib", "sahiba"}]
    by_name = [
        d for d in doctors
        if any(w in _WORD.findall(d.name.lower()) for w in words if len(w) >= 3)
    ]
    if by_name:
        return by_name
    fragments = {frag for w in words for key, frag in _SPECIALTY_WORDS.items() if w.startswith(key)}
    fragments |= {w[:5] for w in words if len(w) >= 5}
    return [d for d in doctors if any(f in d.specialty.lower() for f in fragments)]


def _part_of_day(slot: Slot, tz, part: str | None) -> bool:
    if part is None:
        return True
    hour = slot.starts_at.astimezone(tz).hour
    return {"morning": hour < 12, "afternoon": 12 <= hour < 17, "evening": hour >= 17}[part]


class SchedulerAgent:
    name = "scheduler"

    def __init__(self, scheduling: SchedulingService, extractor: SchedulerExtractor) -> None:
        self._s = scheduling
        self._extractor = extractor

    # ------------------------------------------------------------------ entry
    async def respond(self, message: str, patient_id: UUID, state: SchedulerState) -> SchedulerReply:
        lang = self._language(message, state)
        ex = await self._extractor.extract(message, state, today=self._s.today(), options=state.shown_options)

        if ex is None:
            if not state.active:
                return self._reply(tpl.say("unavailable", lang), "unavailable", lang, state)
            return self._unclear(state, lang)
        if ex.stop:
            return self._reply(tpl.say("stopped", lang), "stopped", lang, SchedulerState())

        flows = {"book", "cancel", "reschedule"}
        if ex.intent == "view":
            return await self._view(patient_id, lang, state)
        if ex.intent in flows and ex.intent != state.flow:
            state = SchedulerState(flow=ex.intent)  # start or switch flow
        elif not state.active:
            return self._reply("", "not_scheduling", lang, state)
        elif ex.intent == "other":
            # A side question mid-flow (e.g. "what is the dentist's fee?",
            # which also names a doctor): the receptionist answers and the
            # flow is kept for the next message.
            return self._reply("", "not_scheduling", lang, state)

        state = state.model_copy(deep=True)
        if state.flow == "book":
            return await self._book(ex, patient_id, state, lang)
        if state.flow == "cancel":
            return await self._cancel(ex, patient_id, state, lang)
        return await self._reschedule(ex, patient_id, state, lang)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _language(message: str, state: SchedulerState) -> Language:
        """Short replies ("2", "haan", "yes") keep the conversation's language."""
        detected = detect_language(message)
        if state.language and detected == "en" and len(message.split()) <= 2:
            return state.language
        return detected

    @staticmethod
    def _has_values(ex: Extraction) -> bool:
        return any(v is not None for v in (ex.doctor, ex.date, ex.time, ex.choice, ex.confirm, ex.reason))

    @staticmethod
    def _reply(text: str, outcome: Outcome, lang: Language, state: SchedulerState,
               appointment: Appointment | None = None) -> SchedulerReply:
        return SchedulerReply(text=text, outcome=outcome, language=lang, state=state, appointment=appointment)

    def _progress(self, text: str, lang: Language, state: SchedulerState) -> SchedulerReply:
        state.unclear_turns = 0
        state.language = lang
        return self._reply(text, "in_progress", lang, state)

    def _unclear(self, state: SchedulerState, lang: Language) -> SchedulerReply:
        if state.unclear_turns >= MAX_UNCLEAR_TURNS:
            return self._reply(tpl.say("gave_up", lang), "stopped", lang, SchedulerState())
        state = state.model_copy(update={"unclear_turns": state.unclear_turns + 1})
        hint = "hint_yes_no" if state.step == "confirm" else "hint_number"
        text = tpl.say("unclear", lang, hint=tpl.say(hint, lang))
        if state.shown_options and state.step != "confirm":
            text += "\n" + tpl.numbered(state.shown_options)
        return self._reply(text, "in_progress", lang, state)

    def _pick(self, items: list, choice: int | None):
        if choice is not None and 1 <= choice <= len(items):
            return items[choice - 1]
        return None

    async def _doctor(self, doctor_id: str | None) -> DoctorSchedule | None:
        if doctor_id is None:
            return None
        return next((d for d in await self._s.doctors() if d.id == doctor_id), None)

    # ------------------------------------------------------------ slot logic
    async def _choose_slot(
        self, ex: Extraction, state: SchedulerState, doctor: DoctorSchedule, lang: Language
    ) -> SchedulerReply | None:
        """Sets state.slot, or returns a reply offering real slots."""
        tz = self._s.tz
        if ex.date and ex.date != state.day:
            state.day, state.slot, state.offered_slots = ex.date, None, []

        if state.step == "slot" and ex.choice is not None:
            picked = self._pick(state.offered_slots, ex.choice)
            if picked is None:
                return self._unclear(state, lang)
            state.slot = picked
        elif ex.time:
            day = state.day or (state.offered_slots[0].astimezone(tz).date() if state.offered_slots else None)
            if day is not None:
                wanted = datetime.combine(day, datetime.strptime(ex.time, "%H:%M").time(), tz)
                if any(s.starts_at == wanted for s in await self._s.available_slots(doctor.id, day)):
                    state.slot = wanted
        if state.slot is not None:
            return None
        return await self._offer_slots(state, doctor, lang, part=ex.part_of_day)

    async def _offer_slots(
        self, state: SchedulerState, doctor: DoctorSchedule, lang: Language, *,
        part: str | None = None, key: str = "slots",
    ) -> SchedulerReply:
        tz = self._s.tz
        slots: list[Slot] = []
        if state.day is not None:
            slots = [s for s in await self._s.available_slots(doctor.id, state.day) if _part_of_day(s, tz, part)]
        if not slots:
            start = (state.day + timedelta(days=1)) if state.day else self._s.today()
            slots = await self._s.next_available(doctor.id, start, limit=MAX_OPTIONS)
            if state.day is not None and slots and key == "slots":
                key = "no_slots_that_day"
        if not slots:
            state.step, state.offered_slots, state.shown_options = "doctor", [], []
            state.doctor_id = None if state.flow == "book" else state.doctor_id
            return self._reply(tpl.say("no_slots_at_all", lang, doctor=doctor.name), "in_progress", lang, state)

        offered = slots[:MAX_OPTIONS]
        state.step = "slot"
        state.offered_slots = [s.starts_at for s in offered]
        state.shown_options = [tpl.when(s.starts_at, tz) for s in offered]
        day = tpl.day_label(datetime.combine(state.day, datetime.min.time(), tz), tz) if state.day else ""
        text = tpl.say(key, lang, doctor=doctor.name, day=day, options=tpl.numbered(state.shown_options))
        return self._progress(text, lang, state)

    # ------------------------------------------------------------------ book
    async def _book(self, ex: Extraction, patient_id: UUID, state: SchedulerState, lang: Language) -> SchedulerReply:
        doctors = await self._s.doctors()
        tz = self._s.tz

        # 1. doctor
        chosen: DoctorSchedule | None = None
        if state.step == "doctor" and ex.choice is not None:
            chosen = self._pick([d for d in doctors if d.id in state.doctor_options] or doctors, ex.choice)
            if chosen is None:
                return self._unclear(state, lang)
        elif ex.doctor:
            matches = resolve_doctors(ex.doctor, doctors)
            if len(matches) == 1:
                chosen = matches[0]
            elif len(matches) > 1:
                state.step, state.doctor_options = "doctor", [d.id for d in matches]
                state.shown_options = [tpl.doctor_line(d) for d in matches]
                state.day = ex.date or state.day
                return self._progress(tpl.say("pick_doctor", lang, options=tpl.numbered(state.shown_options)), lang, state)
        if chosen is not None and chosen.id != state.doctor_id:
            state.doctor_id, state.slot, state.offered_slots = chosen.id, None, []
        doctor = await self._doctor(state.doctor_id)
        if doctor is None:
            state.step, state.doctor_options = "doctor", [d.id for d in doctors]
            state.shown_options = [tpl.doctor_line(d) for d in doctors]
            state.day = ex.date or state.day
            return self._progress(tpl.say("ask_doctor", lang, options=tpl.numbered(state.shown_options)), lang, state)

        # 2. slot (only times the service says are free)
        if state.step != "confirm" or ex.date or ex.time or ex.choice is not None:
            if state.step in {None, "doctor", "slot"} or ex.date or ex.time:
                offer = await self._choose_slot(ex, state, doctor, lang)
                if offer is not None:
                    return offer

        # 3. reason
        if ex.reason:
            state.reason = ex.reason
        if not state.reason:
            state.step, state.shown_options = "reason", []
            return self._progress(tpl.say("ask_reason", lang), lang, state)

        # 4. confirm -> book
        summary = tpl.booking_summary(doctor, state.slot, state.reason, tz)
        if state.step == "confirm" and ex.confirm is True:
            result = await self._s.book(patient_id, doctor.id, state.slot, state.reason)
            if result.success:
                appointment = result.appointment
                text = tpl.say("booked", lang, summary=tpl.booking_summary(doctor, appointment.starts_at, appointment.reason, tz),
                               reference=appointment.reference)
                return self._reply(text, "booked", lang, SchedulerState(), appointment)
            if result.error == "SLOT_UNAVAILABLE":
                state.slot = None
                return await self._offer_slots(state, doctor, lang, key="slot_taken")
            return self._reply(tpl.say("unavailable", lang), "unavailable", lang, SchedulerState())
        if state.step == "confirm" and ex.confirm is False:
            state.slot = None
            return await self._offer_slots(state, doctor, lang, key="declined")
        if state.step == "confirm" and not self._has_values(ex):
            return self._unclear(state, lang)
        state.step, state.shown_options = "confirm", []
        return self._progress(tpl.say("confirm_book", lang, summary=summary), lang, state)

    # ------------------------------------------------------ pick appointment
    async def _pick_appointment(
        self, ex: Extraction, patient_id: UUID, state: SchedulerState, lang: Language
    ) -> Appointment | SchedulerReply:
        upcoming = await self._s.upcoming_appointments(patient_id)
        by_id = {a.id: a for a in upcoming}
        if state.appointment_id in by_id:
            return by_id[state.appointment_id]
        if state.step == "pick_appointment" and ex.choice is not None:
            picked_id = self._pick(state.offered_appointments, ex.choice)
            if picked_id in by_id:
                state.appointment_id = picked_id
                return by_id[picked_id]
            return self._unclear(state, lang)
        if not upcoming:
            return self._reply(tpl.say("no_appointments", lang), "listed", lang, SchedulerState())
        if len(upcoming) == 1:
            state.appointment_id = upcoming[0].id
            return upcoming[0]
        state.step = "pick_appointment"
        state.offered_appointments = [a.id for a in upcoming[:MAX_OPTIONS]]
        state.shown_options = [tpl.appointment_summary(a, self._s.tz) for a in upcoming[:MAX_OPTIONS]]
        return self._progress(tpl.say("pick_appointment", lang, options=tpl.numbered(state.shown_options)), lang, state)

    # ---------------------------------------------------------------- cancel
    async def _cancel(self, ex: Extraction, patient_id: UUID, state: SchedulerState, lang: Language) -> SchedulerReply:
        picked = await self._pick_appointment(ex, patient_id, state, lang)
        if isinstance(picked, SchedulerReply):
            return picked
        summary = tpl.appointment_summary(picked, self._s.tz)
        if state.step == "confirm" and ex.confirm is True:
            result = await self._s.cancel(patient_id, picked.id)
            if result.success:
                return self._reply(tpl.say("cancelled", lang, summary=summary), "cancelled", lang, SchedulerState(), result.appointment)
            key = "not_changeable" if result.error in {"NOT_CHANGEABLE", "APPOINTMENT_NOT_FOUND"} else "unavailable"
            return self._reply(tpl.say(key, lang), "unavailable", lang, SchedulerState())
        if state.step == "confirm" and ex.confirm is False:
            return self._reply(tpl.say("kept", lang), "stopped", lang, SchedulerState())
        if state.step == "confirm":
            return self._unclear(state, lang)
        state.step, state.shown_options = "confirm", []
        return self._progress(tpl.say("confirm_cancel", lang, summary=summary), lang, state)

    # ------------------------------------------------------------ reschedule
    async def _reschedule(self, ex: Extraction, patient_id: UUID, state: SchedulerState, lang: Language) -> SchedulerReply:
        picked = await self._pick_appointment(ex, patient_id, state, lang)
        if isinstance(picked, SchedulerReply):
            return picked
        doctor = await self._doctor(picked.doctor_id)
        if doctor is None:
            return self._reply(tpl.say("not_changeable", lang), "unavailable", lang, SchedulerState())
        state.doctor_id = doctor.id
        if state.step == "pick_appointment":
            state.step = None  # appointment chosen: continue to slot selection
            ex = ex.model_copy(update={"choice": None})

        if state.step != "confirm" or ex.date or ex.time:
            offer = await self._choose_slot(ex, state, doctor, lang)
            if offer is not None:
                return offer

        tz = self._s.tz
        if state.step == "confirm" and ex.confirm is True:
            result = await self._s.reschedule(patient_id, picked.id, state.slot)
            if result.success:
                appointment = result.appointment
                text = tpl.say("rescheduled", lang, summary=tpl.appointment_summary(appointment, tz),
                               reference=appointment.reference)
                return self._reply(text, "rescheduled", lang, SchedulerState(), appointment)
            if result.error == "SLOT_UNAVAILABLE":
                state.slot = None
                return await self._offer_slots(state, doctor, lang, key="slot_taken")
            return self._reply(tpl.say("not_changeable", lang), "unavailable", lang, SchedulerState())
        if state.step == "confirm" and ex.confirm is False:
            state.slot = None
            return await self._offer_slots(state, doctor, lang, key="declined")
        if state.step == "confirm" and not self._has_values(ex):
            return self._unclear(state, lang)
        state.step, state.shown_options = "confirm", []
        text = tpl.say("confirm_reschedule", lang, old=tpl.appointment_summary(picked, tz), new=tpl.when(state.slot, tz))
        return self._progress(text, lang, state)

    # ------------------------------------------------------------------ view
    async def _view(self, patient_id: UUID, lang: Language, state: SchedulerState) -> SchedulerReply:
        upcoming = await self._s.upcoming_appointments(patient_id)
        if not upcoming:
            return self._reply(tpl.say("no_appointments", lang), "listed", lang, state)
        lines = [f"{tpl.appointment_summary(a, self._s.tz)} (Ref {a.reference})" for a in upcoming[:MAX_OPTIONS]]
        return self._reply(tpl.say("list_appointments", lang, options=tpl.numbered(lines)), "listed", lang, state)
