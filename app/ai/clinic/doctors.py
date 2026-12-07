"""Doctor directory (read-only, from the web app's ``doctors`` and
``schedule_windows`` tables). The database is the source of truth for doctor
names, specialties and consultation fees.

``schedule_windows.weekday`` follows JavaScript ``getDay()``: 0 = Sunday ...
6 = Saturday (inferred from data: no Sunday rows, shorter Friday windows,
matching the clinic's "Closed on Sundays").

Working hours describe a doctor's usual week only. Bookable slots must come
from the scheduling service (AI4), never from this directory.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import time as dt_time
from typing import Protocol

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel

from app.ai.rag.text import keyword_terms, normalize_text

WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
_WORDS = re.compile(r"[a-z]+")

# Words that make doctor data relevant even without a name or specialty.
_DOCTOR_WORDS = {
    "doctor", "dr", "specialist", "physician", "consultant", "consultation", "fee", "charge",
    "cost", "price", "kitni", "kitne", "daktar", "language", "speak", "experience",
    "cardiol", "dermatol", "pediatric", "paediatric", "gynec", "gynaec", "dental", "dentist",
    "ent", "child", "children", "skin", "heart", "teeth", "women",
}
_URDU_DOCTOR_WORDS = ("ڈاکٹر", "فیس", "ماہر", "اسپیشلسٹ")


class WorkingWindow(BaseModel):
    weekday: int
    start: dt_time
    end: dt_time


class DoctorProfile(BaseModel):
    id: str
    name: str
    title: str | None = None
    specialty: str
    consultation_fee: int | None = None
    languages: list[str] = []
    experience_years: int | None = None
    working_hours: list[WorkingWindow] = []


class DoctorDirectory(Protocol):
    async def list_active(self) -> list[DoctorProfile]: ...


class InMemoryDoctorDirectory:
    def __init__(self, doctors: list[DoctorProfile]) -> None:
        self._doctors = doctors

    async def list_active(self) -> list[DoctorProfile]:
        return list(self._doctors)


class PostgresDoctorDirectory:
    def __init__(
        self,
        connection: Callable[[], AbstractContextManager[psycopg.Connection]],
        *,
        cache_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._connection = connection
        self._cache_seconds = cache_seconds
        self._clock = clock
        self._cached: tuple[float, list[DoctorProfile]] | None = None

    async def list_active(self) -> list[DoctorProfile]:
        now = self._clock()
        if self._cached and self._cached[0] > now:
            return self._cached[1]
        doctors = await asyncio.to_thread(self._load)
        self._cached = (now + self._cache_seconds, doctors)
        return doctors

    def _load(self) -> list[DoctorProfile]:
        with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "select id, name, title, specialty, consultation_fee, languages, experience_years "
                "from public.doctors where active order by specialty, name"
            )
            doctors = cur.fetchall()
            cur.execute(
                "select w.doctor_id, w.weekday, w.start_time, w.end_time "
                "from public.schedule_windows w join public.doctors d on d.id = w.doctor_id "
                "where d.active order by w.weekday, w.start_time"
            )
            windows: dict[str, list[WorkingWindow]] = defaultdict(list)
            for row in cur.fetchall():
                windows[row["doctor_id"]].append(
                    WorkingWindow(weekday=row["weekday"], start=row["start_time"], end=row["end_time"])
                )
        return [
            DoctorProfile(**{**row, "languages": row["languages"] or []}, working_hours=windows[row["id"]])
            for row in doctors
        ]


def is_doctor_question(text: str, doctors: list[DoctorProfile]) -> bool:
    """True when doctor data could help answer: doctor words, a doctor's name
    or a specialty. Words match exactly, or by shared prefix when both have
    4+ letters ("cardiologist" ~ "cardiology", "fees" ~ "fee")."""
    normalized = normalize_text(text).lower()
    if any(word in normalized for word in _URDU_DOCTOR_WORDS):
        return True
    vocabulary = set(_DOCTOR_WORDS)
    for doctor in doctors:
        vocabulary |= {p.lower().strip(".'") for p in doctor.name.replace("Dr.", "").split() if len(p) > 2}
        vocabulary |= {p.lower().strip(".'") for p in doctor.specialty.split() if len(p) > 2}
    words = set(_WORDS.findall(normalized)) | set(keyword_terms(normalized))
    for word in words:
        for known in vocabulary:
            if word == known:
                return True
            if len(word) >= 4 and len(known) >= 4 and (word.startswith(known[:6]) or known.startswith(word[:6])):
                return True
    return False


def _hours(windows: list[WorkingWindow]) -> str:
    by_day: dict[int, list[str]] = defaultdict(list)
    for w in windows:
        by_day[w.weekday].append(f"{w.start:%H:%M}-{w.end:%H:%M}")
    return "; ".join(f"{WEEKDAYS[day]} {', '.join(spans)}" for day, spans in sorted(by_day.items())) or "not listed"


def format_doctor_directory(doctors: list[DoctorProfile]) -> str:
    lines = []
    for d in doctors:
        fee = f"PKR {d.consultation_fee:,}" if d.consultation_fee is not None else "not listed"
        parts = [
            f"{d.name}" + (f" ({d.title})" if d.title else ""),
            d.specialty,
            f"consultation fee {fee}",
        ]
        if d.languages:
            parts.append("speaks " + ", ".join(d.languages))
        if d.experience_years is not None:
            parts.append(f"{d.experience_years} years experience")
        parts.append("usual hours " + _hours(d.working_hours))
        lines.append("- " + " | ".join(parts))
    return "\n".join(lines)
