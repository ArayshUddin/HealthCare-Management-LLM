"""Doctor availability agent (staff only).

Views: a doctor's weekly hours + upcoming time off, free slots on a date,
who is working on a date. Changes (admin / schedule_manager only): weekly
hours for one weekday, adding or removing time off. Every change is
previewed with the booked appointments it affects and needs an explicit
choice: 1 = apply and keep them, 2 = apply and cancel them (patients are
notified), NO = discard. The service re-checks permission and the affected
list at apply time. Replies are fixed templates built from service results.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from app.ai.agents.doctor_availability.extraction import StaffExtraction, StaffScheduleExtractor, quick_extract
from app.ai.agents.scheduler.agent import resolve_doctors
from app.ai.schedule_admin.models import (
    Actor,
    AffectedAppointment,
    ScheduleChange,
    SchedulePermissionError,
    ScheduleValidationError,
)
from app.ai.schedule_admin.service import (
    WEEKDAY_NAMES,
    ScheduleAdminService,
    can_edit,
    describe_change,
    fmt_moment,
    fmt_windows,
)
from app.ai.scheduling.models import DoctorSchedule, ScheduleWindow
from app.ai.scheduling.service import SchedulingService

logger = logging.getLogger(__name__)

Outcome = Literal[
    "shown", "preview", "applied", "discarded", "stale", "not_permitted", "invalid",
    "in_progress", "stopped", "not_schedule", "unavailable",
]
MAX_LISTED = 8


class StaffScheduleState(BaseModel):
    pending: ScheduleChange | None = None
    pending_has_affected: bool = False
    awaiting: StaffExtraction | None = None  # a request waiting for the doctor to be picked
    doctor_options: list[str] = []
    time_off_options: list[UUID] = []
    remove_doctor_id: str | None = None

    @property
    def active(self) -> bool:
        return bool(self.pending or self.awaiting or self.time_off_options)


class StaffReply(BaseModel):
    text: str
    outcome: Outcome
    state: StaffScheduleState


def _numbered(lines: list[str]) -> str:
    return "\n".join(f"{i}. {line}" for i, line in enumerate(lines, start=1))


class DoctorAvailabilityAgent:
    name = "doctor_availability"

    def __init__(self, admin: ScheduleAdminService, scheduling: SchedulingService, extractor: StaffScheduleExtractor) -> None:
        self._admin = admin
        self._scheduling = scheduling
        self._extractor = extractor

    @staticmethod
    def _reply(text: str, outcome: Outcome, state: StaffScheduleState | None = None) -> StaffReply:
        return StaffReply(text=text, outcome=outcome, state=state or StaffScheduleState())

    # ------------------------------------------------------------------ entry
    async def respond(self, message: str, actor: Actor, state: StaffScheduleState) -> StaffReply:
        doctors = await self._admin.doctors()
        picking = bool(state.awaiting or state.time_off_options)
        ex = quick_extract(message, has_pending=state.pending is not None, picking=picking)
        if ex is None:
            ex = await self._extractor.extract(
                message, today=self._admin.today(), doctors=[f"{d.name} ({d.specialty})" for d in doctors]
            )
        if ex is None:
            if state.active:
                return self._reply("Sorry, I didn't understand. Reply with a number, or 1 / 2 / NO for a pending change.",
                                   "in_progress", state)
            return self._reply("Schedule tools are unavailable right now. Please use the Schedules page.", "unavailable")
        if ex.stop:
            return self._reply("Okay, stopped. Nothing was changed.", "stopped")

        if state.pending is not None and ex.decision is not None:
            return await self._decide(ex.decision, actor, state)
        if state.time_off_options and ex.choice is not None:
            return await self._pick_time_off(ex.choice, actor, state)
        if state.awaiting is not None and ex.choice is not None:
            if not 1 <= ex.choice <= len(state.doctor_options):
                return self._reply("Please reply with one of the numbers above.", "in_progress", state)
            chosen = state.doctor_options[ex.choice - 1]
            return await self._handle(state.awaiting, actor, doctors, forced_doctor=chosen)
        if ex.intent in (None, "other"):
            return self._reply("", "not_schedule", state)
        return await self._handle(ex, actor, doctors)

    # --------------------------------------------------------------- dispatch
    async def _handle(
        self, ex: StaffExtraction, actor: Actor, doctors: list[DoctorSchedule], forced_doctor: str | None = None
    ) -> StaffReply:
        if ex.intent == "who_is_working":
            return await self._who_is_working(ex.date or self._admin.today())

        doctor = next((d for d in doctors if d.id == forced_doctor), None)
        if doctor is None:
            matches = resolve_doctors(ex.doctor or "", doctors) if ex.doctor else []
            if len(matches) != 1:
                options = matches or doctors
                state = StaffScheduleState(awaiting=ex, doctor_options=[d.id for d in options])
                prompt = "Which doctor?" if not matches else "Several doctors match. Which one?"
                return self._reply(f"{prompt}\n{_numbered([f'{d.name} ({d.specialty})' for d in options])}",
                                   "in_progress", state)
            doctor = matches[0]

        if ex.intent == "view_schedule":
            return await self._view(doctor)
        if ex.intent == "availability":
            return await self._availability(doctor, ex.date or self._admin.today())
        if ex.intent in {"set_hours", "add_time_off", "remove_time_off"} and not can_edit(actor.role):
            return self._reply(
                f"Your role ({actor.role.replace('_', ' ')}) can view schedules but cannot change them. "
                "Please ask an administrator or schedule manager.", "not_permitted")
        try:
            if ex.intent == "set_hours":
                return await self._preview_hours(ex, actor, doctor)
            if ex.intent == "add_time_off":
                return await self._preview_time_off(ex, actor, doctor)
            if ex.intent == "remove_time_off":
                return await self._list_time_off(actor, doctor)
        except ScheduleValidationError as exc:
            return self._reply(f"I can't make that change: {exc}", "invalid")
        except SchedulePermissionError:
            return self._reply("Your role cannot change schedules.", "not_permitted")
        return self._reply("", "not_schedule")

    # ----------------------------------------------------------------- views
    async def _view(self, doctor: DoctorSchedule) -> StaffReply:
        tz = self._admin.tz
        lines = [f"{doctor.name} ({doctor.specialty}), {doctor.duration_minutes}-minute appointments", "Weekly hours:"]
        for day in [1, 2, 3, 4, 5, 6, 0]:
            lines.append(f"  {WEEKDAY_NAMES[day][:3]}: {fmt_windows([w for w in doctor.windows if w.weekday == day])}")
        offs = await self._admin.upcoming_time_off(doctor.id)
        lines.append("Upcoming time off:" if offs else "Upcoming time off: none in the next 60 days")
        for t in offs[:MAX_LISTED]:
            reason = f" ({t.reason})" if t.reason else ""
            lines.append(f"  {t.kind}: {fmt_moment(t.starts_at, tz)} to {fmt_moment(t.ends_at, tz)}{reason}")
        lines.append(f"Booked appointments in the next 7 days: {await self._admin.booked_count(doctor.id)}")
        return self._reply("\n".join(lines), "shown")

    async def _availability(self, doctor: DoctorSchedule, day: date) -> StaffReply:
        slots = await self._scheduling.available_slots(doctor.id, day)
        label = f"{day:%a} {day.day} {day:%b}"
        if not slots:
            return self._reply(f"{doctor.name} has no free slots on {label}.", "shown")
        times = ", ".join(s.starts_at.astimezone(self._admin.tz).strftime("%H:%M") for s in slots[:12])
        more = f" (+{len(slots) - 12} more)" if len(slots) > 12 else ""
        return self._reply(f"{doctor.name} on {label}: {len(slots)} free slots: {times}{more}", "shown")

    async def _who_is_working(self, day: date) -> StaffReply:
        working = await self._admin.working_on(day)
        label = f"{day:%a} {day.day} {day:%b}"
        if not working:
            return self._reply(f"No doctors are scheduled on {label}.", "shown")
        lines = [f"Working on {label}:"] + [f"  {d.name} ({d.specialty}): {fmt_windows(w)}" for d, w in working]
        return self._reply("\n".join(lines), "shown")

    # --------------------------------------------------------------- changes
    def _preview_text(self, change: ScheduleChange, doctor: DoctorSchedule, affected: list[AffectedAppointment],
                      before: str | None = None) -> str:
        tz = self._admin.tz
        lines = [f"Proposed change: {describe_change(change, doctor, tz)}" + (f" (currently {before})" if before else "")]
        if affected:
            lines.append(f"This affects {len(affected)} booked appointment(s):")
            lines += [f"  {a.reference}: {fmt_moment(a.starts_at, tz)}" for a in affected[:MAX_LISTED]]
            if len(affected) > MAX_LISTED:
                lines.append(f"  ... and {len(affected) - MAX_LISTED} more")
            lines.append("Reply 1 to apply and KEEP these appointments, 2 to apply and CANCEL them "
                         "(patients are notified), or NO to discard.")
        else:
            lines.append("No booked appointments are affected. Reply YES to apply or NO to discard.")
        return "\n".join(lines)

    def _pending(self, change: ScheduleChange, affected: list[AffectedAppointment]) -> StaffScheduleState:
        return StaffScheduleState(pending=change, pending_has_affected=bool(affected))

    async def _preview_hours(self, ex: StaffExtraction, actor: Actor, doctor: DoctorSchedule) -> StaffReply:
        if ex.weekday is None or (ex.windows is None and not ex.day_off):
            return self._reply("Please say the weekday and the new hours, e.g. \"Friday 10:00-14:00\" "
                               "or \"off on Fridays\".", "invalid")
        windows = [] if ex.day_off else [
            ScheduleWindow(weekday=ex.weekday, start=time.fromisoformat(w.start), end=time.fromisoformat(w.end))
            for w in ex.windows
        ]
        before = fmt_windows([w for w in doctor.windows if w.weekday == ex.weekday])
        change, affected = await self._admin.preview_weekday_hours(actor, doctor.id, ex.weekday, windows)
        return self._reply(self._preview_text(change, doctor, affected, before), "preview", self._pending(change, affected))

    async def _preview_time_off(self, ex: StaffExtraction, actor: Actor, doctor: DoctorSchedule) -> StaffReply:
        if ex.date is None:
            return self._reply("Please say which date(s) the time off is for.", "invalid")
        tz = self._admin.tz
        if ex.start_time and ex.end_time:
            start = datetime.combine(ex.date, time.fromisoformat(ex.start_time), tz)
            end = datetime.combine(ex.date, time.fromisoformat(ex.end_time), tz)
        else:
            start = datetime.combine(ex.date, time.min, tz)
            end = datetime.combine((ex.end_date or ex.date) + timedelta(days=1), time.min, tz)
        change, affected = await self._admin.preview_time_off(actor, doctor.id, start, end, ex.kind or "leave", ex.reason)
        return self._reply(self._preview_text(change, doctor, affected), "preview", self._pending(change, affected))

    async def _list_time_off(self, actor: Actor, doctor: DoctorSchedule) -> StaffReply:
        offs = await self._admin.upcoming_time_off(doctor.id, days=365)
        offs = [t for t in offs if t.doctor_id == doctor.id][:MAX_LISTED]
        if not offs:
            return self._reply(f"{doctor.name} has no upcoming time off to remove.", "shown")
        if len(offs) == 1:
            return await self._preview_removal(actor, doctor, offs[0].id)
        tz = self._admin.tz
        state = StaffScheduleState(time_off_options=[t.id for t in offs], remove_doctor_id=doctor.id)
        lines = [f"{t.kind}: {fmt_moment(t.starts_at, tz)} to {fmt_moment(t.ends_at, tz)}" for t in offs]
        return self._reply(f"Which time off should be removed?\n{_numbered(lines)}", "in_progress", state)

    async def _preview_removal(self, actor: Actor, doctor: DoctorSchedule, time_off_id: UUID) -> StaffReply:
        change, affected = await self._admin.preview_remove_time_off(actor, doctor.id, time_off_id)
        return self._reply(self._preview_text(change, doctor, affected), "preview", self._pending(change, affected))

    async def _pick_time_off(self, choice: int, actor: Actor, state: StaffScheduleState) -> StaffReply:
        if not 1 <= choice <= len(state.time_off_options):
            return self._reply("Please reply with one of the numbers above.", "in_progress", state)
        doctor = await self._admin.doctor(state.remove_doctor_id)
        try:
            return await self._preview_removal(actor, doctor, state.time_off_options[choice - 1])
        except (ScheduleValidationError, SchedulePermissionError) as exc:
            return self._reply(f"I can't make that change: {exc}", "invalid")

    async def _decide(self, decision: str, actor: Actor, state: StaffScheduleState) -> StaffReply:
        if decision == "no":
            return self._reply("Discarded. Nothing was changed.", "discarded")
        if decision == "yes" and state.pending_has_affected:
            return self._reply("This change affects booked appointments. Reply 1 to KEEP them, "
                               "2 to CANCEL them (patients are notified), or NO to discard.", "in_progress", state)
        change = state.pending
        try:
            result = await self._admin.apply(change, actor, cancel_affected=decision == "cancel")
        except SchedulePermissionError:
            return self._reply("Your role cannot change schedules. Nothing was changed.", "not_permitted")
        except ScheduleValidationError as exc:
            return self._reply(f"The change could not be applied: {exc} Nothing was changed.", "invalid")
        doctor = await self._admin.doctor(change.doctor_id)
        if result.stale:
            refreshed = change.model_copy(update={"affected_ids": [a.id for a in result.affected]})
            text = ("Bookings changed since the preview, so nothing was applied yet.\n"
                    + self._preview_text(refreshed, doctor, result.affected))
            return self._reply(text, "stale", self._pending(refreshed, result.affected))
        lines = [f"Done: {describe_change(change, doctor, self._admin.tz)}."]
        if result.kept:
            lines.append(f"Kept {len(result.kept)} affected appointment(s): "
                         + ", ".join(a.reference for a in result.kept) + ". Please follow up with these patients.")
        if result.cancelled:
            lines.append(f"Cancelled {len(result.cancelled)} appointment(s) and notified the patients: "
                         + ", ".join(a.reference for a in result.cancelled) + ".")
        lines.append("Recorded in the audit log.")
        return self._reply("\n".join(lines), "applied")
