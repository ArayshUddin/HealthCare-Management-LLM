"""Pure slot generation. Times are computed in the clinic's timezone and
returned timezone-aware; storage is UTC (timestamptz)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from app.ai.scheduling.models import DoctorSchedule, Slot

Interval = tuple[datetime, datetime]


def js_weekday(day: date) -> int:
    """Python Monday=0 -> JavaScript Sunday=0."""
    return (day.weekday() + 1) % 7


def candidate_slots(doctor: DoctorSchedule, day: date, tz: ZoneInfo) -> list[Slot]:
    """Every slot on the doctor's grid for ``day``, ignoring bookings and rules."""
    step = timedelta(minutes=doctor.duration_minutes)
    slots: list[Slot] = []
    for window in sorted(doctor.windows, key=lambda w: w.start):
        if window.weekday != js_weekday(day):
            continue
        start = datetime.combine(day, window.start, tz)
        end = datetime.combine(day, window.end, tz)
        while start + step <= end:
            slots.append(Slot(doctor_id=doctor.id, starts_at=start, ends_at=start + step))
            start += step
    return slots


def _overlaps(slot: Slot, busy: list[Interval]) -> bool:
    return any(slot.starts_at < b_end and b_start < slot.ends_at for b_start, b_end in busy)


def available_slots(
    doctor: DoctorSchedule,
    day: date,
    *,
    tz: ZoneInfo,
    busy: list[Interval],
    now: datetime,
    lead_time: timedelta,
    horizon: timedelta,
) -> list[Slot]:
    earliest, latest = now + lead_time, now + horizon
    return [
        s
        for s in candidate_slots(doctor, day, tz)
        if earliest <= s.starts_at <= latest and not _overlaps(s, busy)
    ]


def day_bounds(day: date, tz: ZoneInfo) -> Interval:
    start = datetime.combine(day, datetime.min.time(), tz)
    return start, start + timedelta(days=1)
