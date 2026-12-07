"""Deterministic correction of LLM-resolved dates.

Models are unreliable with relative weekdays (live: "next Monday" on a Friday
was resolved to the following Saturday). If a message names exactly one
weekday and the extracted date falls on a different weekday, the date is
replaced by the next occurrence of the named weekday after today (today
itself only when the message also says today).
"""

from __future__ import annotations

import re
from datetime import date, timedelta

from app.ai.rag.text import normalize_text

# Python weekday numbers: Monday = 0 ... Sunday = 6
_LATIN = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
    # Roman Urdu
    "peer": 0, "pir": 0, "mangal": 1, "budh": 2, "jumerat": 3, "jumeraat": 3, "jumma": 4, "juma": 4,
    "itwar": 6, "itwaar": 6, "atwar": 6,
}
_URDU = {"پیر": 0, "منگل": 1, "بدھ": 2, "جمعرات": 3, "جمعہ": 4, "اتوار": 6}
_WORD = re.compile(r"[a-z]+")
_TODAY = re.compile(r"\b(today|aaj)\b|آج", re.IGNORECASE)


def mentioned_weekdays(message: str) -> set[int]:
    text = normalize_text(message).lower()
    found = {_LATIN[w] for w in _WORD.findall(text) if w in _LATIN}
    found |= {day for word, day in _URDU.items() if word in text}
    return found


def reconcile_weekday(message: str, extracted: date | None, today: date) -> date | None:
    """Return ``extracted``, corrected to the weekday the message names."""
    if extracted is None:
        return None
    days = mentioned_weekdays(message)
    if len(days) != 1:
        return extracted
    target = days.pop()
    if extracted.weekday() == target:
        return extracted
    delta = (target - today.weekday()) % 7
    if delta == 0 and not _TODAY.search(message):
        delta = 7
    return today + timedelta(days=delta)
