"""Numeric grounding check.

Wrong fees, times and phone numbers are the most harmful hallucinations for a
clinic receptionist. Every number in a reply must appear in the evidence the
model was given (documents, doctor directory, the patient's own message).
Very small plain numbers (0-3) are ignored because they are usually counts.
"""

from __future__ import annotations

import re
import unicodedata

_TIME = re.compile(r"\b(\d{1,2})[:.](\d{2})\b(?:\s*([ap])\.?\s*m\b\.?)?", re.IGNORECASE)
_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _ascii_digits(text: str) -> str:
    # Arabic-Indic / Extended Arabic-Indic digits (Urdu) -> ASCII
    return "".join(str(unicodedata.digit(ch)) if ch.isdigit() and not ch.isascii() else ch for ch in text)


def _to_24h(hour: int, meridiem: str) -> int:
    meridiem = meridiem.lower()
    if meridiem == "p" and hour < 12:
        return hour + 12
    if meridiem == "a" and hour == 12:
        return 0
    return hour


def _parse_times(text: str) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """(exact, ambiguous) times. Exact: 24-hour (h, m) for times with AM/PM or
    written 13:00-23:59 / 0:xx. Ambiguous: (h % 12, m) for bare 1:00-12:59,
    which may mean either half of the day."""
    exact, ambiguous = set(), set()
    for h, m, ap in _TIME.findall(text):
        hour, minute = int(h), int(m)
        if ap:
            exact.add((_to_24h(hour, ap), minute))
        elif hour > 12 or hour == 0:
            exact.add((hour, minute))
        else:
            ambiguous.add((hour % 12, minute))
    return exact, ambiguous


def _time_known(hour: int, minute: int, ambiguous_in_reply: bool,
                exact: set[tuple[int, int]], ambiguous: set[tuple[int, int]]) -> bool:
    if (hour % 12, minute) in ambiguous:  # source did not say which half of the day
        return True
    if ambiguous_in_reply:  # reply "9:00" matches source 9:00 AM or 9:00 PM
        return (hour, minute) in exact or (hour + 12, minute) in exact
    return (hour, minute) in exact


def _times(text: str) -> set[tuple[int, int]]:
    exact, ambiguous = _parse_times(text)
    return exact | ambiguous


def _numbers(text: str) -> set[str]:
    without_times = _TIME.sub(" ", text)
    values = set()
    for raw in _NUMBER.findall(without_times):
        value = raw.replace(",", "")
        value = value.rstrip("0").rstrip(".") if "." in value else value.lstrip("0") or "0"
        values.add(value)
    return values


def ungrounded_numbers(reply: str, evidence: list[str]) -> list[str]:
    reply = _ascii_digits(reply)
    source = _ascii_digits("\n".join(evidence))
    exact, ambiguous = _parse_times(source)
    source_times = exact | ambiguous
    source_numbers = _numbers(source)
    # A time's hour counts as a known number ("9 AM" is grounded by "9:00"),
    # in both 12- and 24-hour form ("9 PM" / "21" are grounded by "9:00 PM").
    source_numbers |= {str(h) for h, _ in source_times} | {str(h % 12 or 12) for h, _ in source_times}

    missing = []
    for h, m, ap in _TIME.findall(reply):
        hour, minute = int(h), int(m)
        if ap:
            hour = _to_24h(hour, ap)
        bare = not ap and 1 <= hour <= 12
        if not _time_known(hour, minute, bare, exact, ambiguous):
            missing.append(f"{hour}:{minute:02d}")
    for value in sorted(_numbers(reply)):
        try:
            small = float(value) <= 3
        except ValueError:
            small = False
        if not small and value not in source_numbers:
            missing.append(value)
    return missing
