import asyncio
from datetime import date

from tests.support.scheduling import OTHER_PATIENT, PATIENT, TZ, at, make_service


def run(coro):
    return asyncio.run(coro)


def _times(slots):
    return [s.starts_at.astimezone(TZ).strftime("%H:%M") for s in slots]


def test_slots_follow_windows_duration_and_skip_lunch() -> None:
    service, _ = make_service()
    slots = run(service.available_slots("doc-cardio", date(2026, 12, 9)))  # Wednesday
    times = _times(slots)
    assert times[:3] == ["09:00", "09:30", "10:00"]
    assert "13:00" not in times and "13:30" not in times  # lunch break
    assert times[-1] == "16:30"  # last 30-min slot ends at 17:00
    assert len(times) == 8 + 6


def test_no_slots_on_non_working_day() -> None:
    service, _ = make_service()
    assert run(service.available_slots("doc-cardio", date(2026, 12, 8))) == []  # Tuesday


def test_past_slots_and_lead_time_are_excluded() -> None:
    service, _ = make_service()  # now = Mon 08:00, lead time 2h
    times = _times(run(service.available_slots("doc-cardio", date(2026, 12, 7))))
    assert times[0] == "10:00"


def test_booking_horizon_is_enforced() -> None:
    service, _ = make_service()
    assert run(service.available_slots("doc-cardio", date(2027, 1, 18))) == []  # > 30 days


def test_time_off_blocks_slots() -> None:
    service, _ = make_service(time_off={"doc-cardio": [(at(9, 9), at(9, 13))]})
    times = _times(run(service.available_slots("doc-cardio", date(2026, 12, 9))))
    assert times[0] == "14:00"


def test_book_success_then_slot_disappears() -> None:
    service, repo = make_service()
    result = run(service.book(PATIENT, "doc-cardio", at(9, 10), "Routine check-up"))
    assert result.success and result.appointment.reference.startswith("AH-")
    assert result.appointment.ends_at == at(9, 10, 30)
    assert "10:00" not in _times(run(service.available_slots("doc-cardio", date(2026, 12, 9))))


def test_double_booking_is_prevented() -> None:
    service, _ = make_service()
    assert run(service.book(PATIENT, "doc-cardio", at(9, 10), "Check-up")).success
    second = run(service.book(OTHER_PATIENT, "doc-cardio", at(9, 10), "Check-up"))
    assert not second.success and second.error == "SLOT_UNAVAILABLE"


def test_simultaneous_bookings_only_one_wins() -> None:
    service, _ = make_service()

    async def race():
        return await asyncio.gather(
            service.book(PATIENT, "doc-cardio", at(9, 11), "Check-up"),
            service.book(OTHER_PATIENT, "doc-cardio", at(9, 11), "Check-up"),
        )

    results = run(race())
    assert sorted(r.success for r in results) == [False, True]


def test_off_grid_outside_hours_and_too_soon_are_rejected() -> None:
    service, _ = make_service()
    for when in (at(9, 10, 10), at(9, 13), at(9, 20), at(7, 9)):
        assert run(service.book(PATIENT, "doc-cardio", when, "Check-up")).error == "SLOT_UNAVAILABLE"


def test_empty_reason_and_unknown_doctor_are_rejected() -> None:
    service, _ = make_service()
    assert run(service.book(PATIENT, "doc-cardio", at(9, 10), "   ")).error == "INVALID_REQUEST"
    assert run(service.book(PATIENT, "doc-nope", at(9, 10), "x")).error == "DOCTOR_NOT_FOUND"


def test_reason_is_bounded() -> None:
    service, _ = make_service()
    result = run(service.book(PATIENT, "doc-cardio", at(9, 10), "x" * 1000))
    assert len(result.appointment.reason) == 200


def test_cancel_requires_ownership() -> None:
    service, _ = make_service()
    booked = run(service.book(PATIENT, "doc-cardio", at(9, 10), "Check-up")).appointment
    wrong = run(service.cancel(OTHER_PATIENT, booked.id))
    assert wrong.error == "APPOINTMENT_NOT_FOUND"
    right = run(service.cancel(PATIENT, booked.id))
    assert right.success and right.appointment.status == "cancelled"
    assert "10:00" in _times(run(service.available_slots("doc-cardio", date(2026, 12, 9))))  # slot freed
    assert run(service.cancel(PATIENT, booked.id)).error == "NOT_CHANGEABLE"


def test_reschedule_moves_booking_and_keeps_reference() -> None:
    service, repo = make_service()
    booked = run(service.book(PATIENT, "doc-cardio", at(9, 10), "Check-up")).appointment
    moved = run(service.reschedule(PATIENT, booked.id, at(11, 9)))
    assert moved.success and moved.appointment.reference == booked.reference
    assert repo.appointments[booked.id].status == "cancelled"
    assert [a.starts_at for a in run(service.upcoming_appointments(PATIENT))] == [at(11, 9)]


def test_failed_reschedule_keeps_original_booking() -> None:
    service, repo = make_service()
    mine = run(service.book(PATIENT, "doc-cardio", at(9, 10), "Check-up")).appointment
    run(service.book(OTHER_PATIENT, "doc-cardio", at(11, 9), "Check-up"))
    failed = run(service.reschedule(PATIENT, mine.id, at(11, 9)))
    assert failed.error == "SLOT_UNAVAILABLE"
    assert repo.appointments[mine.id].status == "booked"


def test_reschedule_requires_ownership() -> None:
    service, _ = make_service()
    mine = run(service.book(PATIENT, "doc-cardio", at(9, 10), "Check-up")).appointment
    assert run(service.reschedule(OTHER_PATIENT, mine.id, at(11, 9))).error == "APPOINTMENT_NOT_FOUND"


def test_next_available_skips_full_days() -> None:
    service, _ = make_service()
    slots = run(service.next_available("doc-derm", date(2026, 12, 7), limit=3))  # Tue only
    assert [s.starts_at.astimezone(TZ).strftime("%a %H:%M") for s in slots] == ["Tue 11:00", "Tue 11:30", "Tue 12:00"]
    assert slots[0].starts_at.astimezone(TZ).date() == date(2026, 12, 8)


def test_upcoming_lists_only_own_future_bookings() -> None:
    service, _ = make_service()
    run(service.book(PATIENT, "doc-cardio", at(9, 10), "a"))
    run(service.book(OTHER_PATIENT, "doc-cardio", at(9, 11), "b"))
    assert len(run(service.upcoming_appointments(PATIENT))) == 1


def test_past_appointments_cannot_be_cancelled() -> None:
    service, repo = make_service()
    booked = run(service.book(PATIENT, "doc-cardio", at(9, 10), "a")).appointment
    later, _ = make_service(now=at(9, 11))
    later._repo = repo  # same data, clock after the appointment started
    assert run(later.upcoming_appointments(PATIENT)) == []
    assert run(later.cancel(PATIENT, booked.id)).error == "NOT_CHANGEABLE"
