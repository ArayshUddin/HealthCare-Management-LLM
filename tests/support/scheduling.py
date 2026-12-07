"""Shared fixtures for scheduling tests. MOCK data only."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

from app.ai.scheduling.models import DoctorSchedule, ScheduleWindow
from app.ai.scheduling.repository import InMemoryScheduleRepository
from app.ai.scheduling.service import SchedulingService

TZ = ZoneInfo("Asia/Karachi")
# Monday 7 Dec 2026, 08:00 in Karachi
NOW = datetime(2026, 12, 7, 8, 0, tzinfo=TZ).astimezone(UTC)
PATIENT = uuid.UUID("00000000-0000-0000-0000-00000000000a")
OTHER_PATIENT = uuid.UUID("00000000-0000-0000-0000-00000000000b")


def weekday_windows(*days: int, start=time(9), end=time(13), lunch_end=time(14), close=time(17)) -> list[ScheduleWindow]:
    windows = []
    for day in days:
        windows.append(ScheduleWindow(weekday=day, start=start, end=end))
        windows.append(ScheduleWindow(weekday=day, start=lunch_end, end=close))
    return windows


DOCTORS = [
    DoctorSchedule(id="doc-cardio", name="Dr. Sana Iqbal", specialty="Cardiology", duration_minutes=30,
                   windows=weekday_windows(1, 3, 5)),  # Mon, Wed, Fri
    DoctorSchedule(id="doc-gp-1", name="Dr. Ahmed Raza", specialty="General Medicine", duration_minutes=20,
                   windows=weekday_windows(1, 2, 3, 4, 5)),
    DoctorSchedule(id="doc-gp-2", name="Dr. Shahriyar Ali", specialty="General Medicine", duration_minutes=20,
                   windows=weekday_windows(2, 4, 6)),
    DoctorSchedule(id="doc-derm", name="Dr. Ayesha Malik", specialty="Dermatology", duration_minutes=30,
                   windows=[ScheduleWindow(weekday=2, start=time(11), end=time(15))]),
]


def at(day: int, hour: int, minute: int = 0) -> datetime:
    """A Karachi time on December ``day`` 2026."""
    return datetime(2026, 12, day, hour, minute, tzinfo=TZ)


def make_service(*, now: datetime = NOW, time_off=None) -> tuple[SchedulingService, InMemoryScheduleRepository]:
    repo = InMemoryScheduleRepository(DOCTORS, time_off=time_off)
    service = SchedulingService(
        repo, timezone="Asia/Karachi", lead_time=timedelta(hours=2), horizon=timedelta(days=30),
        clock=lambda: now,
    )
    return service, repo
