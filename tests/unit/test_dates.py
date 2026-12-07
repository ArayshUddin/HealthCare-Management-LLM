from datetime import date

import pytest

from app.ai.dates import mentioned_weekdays, reconcile_weekday

FRIDAY = date(2026, 12, 4)


@pytest.mark.parametrize(
    ("message", "llm_date", "expected"),
    [
        # Regression from the live run: "next Monday" on a Friday came back as Saturday 12 Dec.
        ("Dr. Ahmed is on leave next Monday", date(2026, 12, 12), date(2026, 12, 7)),
        ("Dr. Ahmed is on leave next Monday", date(2026, 12, 7), date(2026, 12, 7)),  # already right
        ("book me for Wednesday", date(2026, 12, 10), date(2026, 12, 9)),
        ("agle peer ka appointment", date(2026, 12, 8), date(2026, 12, 7)),
        ("بدھ کو اپوائنٹمنٹ", date(2026, 12, 4), date(2026, 12, 9)),
        ("Friday please", date(2026, 12, 5), date(2026, 12, 11)),  # same weekday as today -> next week
        ("today, Friday", date(2026, 12, 5), date(2026, 12, 4)),
        ("move it from Monday to Wednesday", date(2026, 12, 9), date(2026, 12, 9)),  # two weekdays: untouched
        ("tomorrow", date(2026, 12, 5), date(2026, 12, 5)),  # no weekday named: untouched
    ],
)
def test_reconcile_weekday(message: str, llm_date: date, expected: date) -> None:
    assert reconcile_weekday(message, llm_date, FRIDAY) == expected


def test_no_date_stays_none() -> None:
    assert reconcile_weekday("Monday", None, FRIDAY) is None


def test_mentioned_weekdays() -> None:
    assert mentioned_weekdays("Jumma aur Itwar") == {4, 6}
    assert mentioned_weekdays("Mondays are busy") == set()  # plural is not a date reference
