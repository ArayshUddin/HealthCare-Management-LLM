"""Schedule management rules (deterministic).

preview_* validates a requested change and lists the booked appointments it
would affect; apply re-checks permissions, recomputes the affected list (if it
changed since the preview the change is NOT applied and must be confirmed
again), then applies it in one transaction. Affected appointments are only
cancelled when the staff member explicitly chose that.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from uuid import UUID
from zoneinfo import ZoneInfo

from app.ai.schedule_admin.models import (
    EDITOR_ROLES,
    Actor,
    AffectedAppointment,
    ApplyResult,
    ScheduleChange,
    SchedulePermissionError,
    ScheduleValidationError,
    TimeOff,
    TimeOffKind,
)
from app.ai.schedule_admin.repository import ScheduleAdminRepository
from app.ai.scheduling.models import DoctorSchedule, ScheduleWindow
from app.ai.scheduling.repository import utc_now
from app.ai.scheduling.slots import js_weekday

WEEKDAY_NAMES = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
EARLIEST, LATEST = time(6, 0), time(23, 0)
MAX_TIME_OFF = timedelta(days=90)
LOOKAHEAD = timedelta(days=180)  # how far ahead affected bookings are searched


def can_edit(role: str) -> bool:
    return role in EDITOR_ROLES


class ScheduleAdminService:
    def __init__(self, repository: ScheduleAdminRepository, *, timezone: str = "Asia/Karachi", clock=utc_now) -> None:
        self._repo = repository
        self.tz = ZoneInfo(timezone)
        self._clock = clock

    def now(self) -> datetime:
        return self._clock()

    def today(self) -> date:
        return self.now().astimezone(self.tz).date()

    async def doctors(self) -> list[DoctorSchedule]:
        return await self._repo.active_doctors()

    async def doctor(self, doctor_id: str) -> DoctorSchedule | None:
        return next((d for d in await self.doctors() if d.id == doctor_id), None)

    async def upcoming_time_off(self, doctor_id: str, days: int = 60) -> list[TimeOff]:
        now = self.now()
        return await self._repo.time_off(doctor_id, now, now + timedelta(days=days))

    async def booked_count(self, doctor_id: str, days: int = 7) -> int:
        now = self.now()
        return len(await self._repo.booked(doctor_id, now, now + timedelta(days=days)))

    async def working_on(self, day: date) -> list[tuple[DoctorSchedule, list[ScheduleWindow]]]:
        """Doctors with hours on ``day`` that are not on full-day time off."""
        start = datetime.combine(day, time.min, self.tz)
        end = start + timedelta(days=1)
        result = []
        for doctor in await self.doctors():
            windows = [w for w in doctor.windows if w.weekday == js_weekday(day)]
            if not windows:
                continue
            offs = await self._repo.time_off(doctor.id, start, end)
            if any(t.starts_at <= datetime.combine(day, w.start, self.tz) and
                   t.ends_at >= datetime.combine(day, w.end, self.tz) for t in offs for w in windows):
                continue
            result.append((doctor, sorted(windows, key=lambda w: w.start)))
        return result

    # ------------------------------------------------------------- previews
    async def _require_doctor(self, doctor_id: str) -> DoctorSchedule:
        doctor = await self.doctor(doctor_id)
        if doctor is None:
            raise ScheduleValidationError("That doctor was not found or is inactive.")
        return doctor

    @staticmethod
    def _require_editor(actor: Actor) -> None:
        if not can_edit(actor.role):
            raise SchedulePermissionError(actor.role)

    def _validate_windows(self, doctor: DoctorSchedule, windows: list[ScheduleWindow]) -> list[ScheduleWindow]:
        ordered = sorted(windows, key=lambda w: w.start)
        for w in ordered:
            if not (EARLIEST <= w.start < w.end <= LATEST):
                raise ScheduleValidationError("Working hours must be between 06:00 and 23:00, with the end after the start.")
            minutes = (datetime.combine(date.min, w.end) - datetime.combine(date.min, w.start)).seconds // 60
            if minutes < doctor.duration_minutes:
                raise ScheduleValidationError(
                    f"Each window must fit at least one {doctor.duration_minutes}-minute appointment."
                )
        for a, b in zip(ordered, ordered[1:]):
            if b.start < a.end:
                raise ScheduleValidationError("Working windows on the same day must not overlap.")
        return ordered

    def _outside(self, appointment: AffectedAppointment, windows: list[ScheduleWindow]) -> bool:
        local_start = appointment.starts_at.astimezone(self.tz)
        local_end = appointment.ends_at.astimezone(self.tz)
        return not any(w.start <= local_start.time() and local_end.time() <= w.end for w in windows)

    async def _affected_by_hours(self, doctor_id: str, weekday: int, windows: list[ScheduleWindow]) -> list[AffectedAppointment]:
        now = self.now()
        booked = await self._repo.booked(doctor_id, now, now + LOOKAHEAD)
        return [
            a for a in booked
            if js_weekday(a.starts_at.astimezone(self.tz).date()) == weekday and self._outside(a, windows)
        ]

    async def _affected_by_interval(self, doctor_id: str, start: datetime, end: datetime) -> list[AffectedAppointment]:
        booked = await self._repo.booked(doctor_id, start - timedelta(days=1), end)
        return [a for a in booked if a.starts_at < end and start < a.ends_at]

    async def preview_weekday_hours(
        self, actor: Actor, doctor_id: str, weekday: int, windows: list[ScheduleWindow]
    ) -> tuple[ScheduleChange, list[AffectedAppointment]]:
        self._require_editor(actor)
        doctor = await self._require_doctor(doctor_id)
        if not 0 <= weekday <= 6:
            raise ScheduleValidationError("Unknown weekday.")
        new_day = [w.model_copy(update={"weekday": weekday}) for w in self._validate_windows(doctor, windows)]
        affected = await self._affected_by_hours(doctor_id, weekday, new_day)
        change = ScheduleChange(kind="set_weekday_hours", doctor_id=doctor_id, weekday=weekday,
                                windows=new_day, affected_ids=[a.id for a in affected])
        return change, affected

    async def preview_time_off(
        self, actor: Actor, doctor_id: str, start: datetime, end: datetime, kind: TimeOffKind, reason: str | None
    ) -> tuple[ScheduleChange, list[AffectedAppointment]]:
        self._require_editor(actor)
        await self._require_doctor(doctor_id)
        if end <= start:
            raise ScheduleValidationError("Time off must end after it starts.")
        if end <= self.now():
            raise ScheduleValidationError("That time is already in the past.")
        if end - start > MAX_TIME_OFF:
            raise ScheduleValidationError("Time off can be at most 90 days at once.")
        affected = await self._affected_by_interval(doctor_id, start, end)
        change = ScheduleChange(kind="add_time_off", doctor_id=doctor_id, starts_at=start, ends_at=end,
                                time_off_kind=kind, reason=(reason or "")[:200] or None,
                                affected_ids=[a.id for a in affected])
        return change, affected

    async def preview_remove_time_off(
        self, actor: Actor, doctor_id: str, time_off_id: UUID
    ) -> tuple[ScheduleChange, list[AffectedAppointment]]:
        self._require_editor(actor)
        if not any(t.id == time_off_id for t in await self.upcoming_time_off(doctor_id, days=365)):
            raise ScheduleValidationError("That time-off entry was not found for this doctor.")
        return ScheduleChange(kind="remove_time_off", doctor_id=doctor_id, time_off_id=time_off_id), []

    # ----------------------------------------------------------------- apply
    async def _current_affected(self, change: ScheduleChange) -> list[AffectedAppointment]:
        if change.kind == "set_weekday_hours":
            return await self._affected_by_hours(change.doctor_id, change.weekday, change.windows)
        if change.kind == "add_time_off":
            return await self._affected_by_interval(change.doctor_id, change.starts_at, change.ends_at)
        return []

    async def apply(self, change: ScheduleChange, actor: Actor, *, cancel_affected: bool) -> ApplyResult:
        self._require_editor(actor)  # re-checked at apply time, never trusted from the preview
        doctor = await self._require_doctor(change.doctor_id)
        affected = await self._current_affected(change)
        if {a.id for a in affected} != set(change.affected_ids):
            return ApplyResult(applied=False, stale=True, affected=affected)
        cancel_ids = [a.id for a in affected] if cancel_affected else []
        summary = describe_change(change, doctor, self.tz) + (
            f"; cancelled {len(cancel_ids)} appointment(s)" if cancel_ids else
            (f"; kept {len(affected)} affected appointment(s)" if affected else "")
        )

        if change.kind == "set_weekday_hours":
            others = [w for w in doctor.windows if w.weekday != change.weekday]
            cancelled = await self._repo.replace_windows(change.doctor_id, others + change.windows, cancel_ids, actor, summary)
        elif change.kind == "add_time_off":
            cancelled = await self._repo.add_time_off(
                change.doctor_id, change.time_off_kind, change.starts_at, change.ends_at, change.reason,
                cancel_ids, actor, summary,
            )
        else:
            if not await self._repo.remove_time_off(change.doctor_id, change.time_off_id, actor, summary):
                raise ScheduleValidationError("That time-off entry no longer exists.")
            cancelled = []
        cancelled_ids = {a.id for a in cancelled}
        return ApplyResult(applied=True, cancelled=cancelled,
                           kept=[a for a in affected if a.id not in cancelled_ids])


def fmt_windows(windows: list[ScheduleWindow]) -> str:
    return ", ".join(f"{w.start:%H:%M}-{w.end:%H:%M}" for w in sorted(windows, key=lambda w: w.start)) or "off"


def fmt_moment(moment: datetime, tz: ZoneInfo) -> str:
    local = moment.astimezone(tz)
    return f"{local:%a} {local.day} {local:%b} {local:%Y}, {local:%H:%M}"


def describe_change(change: ScheduleChange, doctor: DoctorSchedule, tz: ZoneInfo) -> str:
    if change.kind == "set_weekday_hours":
        return f"{doctor.name}: {WEEKDAY_NAMES[change.weekday]} hours set to {fmt_windows(change.windows)}"
    if change.kind == "add_time_off":
        return (f"{doctor.name}: {change.time_off_kind} from {fmt_moment(change.starts_at, tz)} "
                f"to {fmt_moment(change.ends_at, tz)}")
    return f"{doctor.name}: time off removed"
