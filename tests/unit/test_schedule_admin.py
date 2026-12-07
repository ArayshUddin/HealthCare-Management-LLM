import asyncio
import uuid
from datetime import date, time

import pytest

from app.ai.schedule_admin.models import Actor, SchedulePermissionError, ScheduleValidationError
from app.ai.schedule_admin.repository import InMemoryScheduleAdminRepository
from app.ai.schedule_admin.service import ScheduleAdminService
from app.ai.scheduling.models import ScheduleWindow
from tests.support.scheduling import NOW, OTHER_PATIENT, PATIENT, at, make_service

ADMIN = Actor(staff_id=uuid.uuid4(), role="admin", name="Ayesha (admin)")
MANAGER = Actor(staff_id=uuid.uuid4(), role="schedule_manager")
RECEPTIONIST = Actor(staff_id=uuid.uuid4(), role="receptionist")


def run(coro):
    return asyncio.run(coro)


def setup():
    scheduling, schedule_repo = make_service()
    admin_repo = InMemoryScheduleAdminRepository(schedule_repo)
    return ScheduleAdminService(admin_repo, clock=lambda: NOW), admin_repo, scheduling


def w(start: int, end: int, weekday: int = 5) -> ScheduleWindow:
    return ScheduleWindow(weekday=weekday, start=time(start), end=time(end))


def test_receptionist_cannot_preview_or_apply_changes() -> None:
    service, _, _ = setup()
    with pytest.raises(SchedulePermissionError):
        run(service.preview_weekday_hours(RECEPTIONIST, "doc-cardio", 5, [w(10, 14)]))
    change, _ = run(service.preview_weekday_hours(ADMIN, "doc-cardio", 5, [w(10, 14)]))
    with pytest.raises(SchedulePermissionError):  # a preview made by someone else is not enough
        run(service.apply(change, RECEPTIONIST, cancel_affected=False))


@pytest.mark.parametrize(
    ("windows", "message"),
    [
        ([w(14, 10)], "end after the start"),
        ([w(5, 10)], "between 06:00 and 23:00"),
        ([w(9, 12), w(11, 14)], "must not overlap"),
        ([ScheduleWindow(weekday=5, start=time(9), end=time(9, 15))], "30-minute"),
    ],
)
def test_invalid_hours_are_rejected(windows, message) -> None:
    service, _, _ = setup()
    with pytest.raises(ScheduleValidationError, match=message):
        run(service.preview_weekday_hours(ADMIN, "doc-cardio", 5, windows))


def test_hours_change_lists_only_appointments_outside_new_hours() -> None:
    service, repo, scheduling = setup()
    inside = run(scheduling.book(PATIENT, "doc-cardio", at(11, 10), "a")).appointment   # Fri 10:00
    outside = run(scheduling.book(OTHER_PATIENT, "doc-cardio", at(11, 9), "b")).appointment  # Fri 09:00
    wednesday = run(scheduling.book(PATIENT, "doc-cardio", at(9, 9), "c")).appointment  # other weekday
    change, affected = run(service.preview_weekday_hours(ADMIN, "doc-cardio", 5, [w(10, 14)]))
    assert [a.id for a in affected] == [outside.id]
    assert inside.id not in change.affected_ids and wednesday.id not in change.affected_ids


def test_apply_and_keep_does_not_cancel_anything() -> None:
    service, repo, scheduling = setup()
    outside = run(scheduling.book(PATIENT, "doc-cardio", at(11, 9), "b")).appointment
    change, _ = run(service.preview_weekday_hours(MANAGER, "doc-cardio", 5, [w(10, 14)]))
    result = run(service.apply(change, MANAGER, cancel_affected=False))
    assert result.applied and [a.id for a in result.kept] == [outside.id] and result.cancelled == []
    assert repo.notifications == []
    fridays = [x for x in run(service.doctor("doc-cardio")).windows if x.weekday == 5]
    assert [(x.start, x.end) for x in fridays] == [(time(10), time(14))]
    assert repo.audit[0]["action"] == "schedule.update" and "kept 1" in repo.audit[0]["summary"]
    # other weekdays untouched
    assert any(x.weekday == 1 for x in run(service.doctor("doc-cardio")).windows)


def test_apply_and_cancel_notifies_patients_and_frees_new_slots_correctly() -> None:
    service, repo, scheduling = setup()
    outside = run(scheduling.book(PATIENT, "doc-cardio", at(11, 9), "b")).appointment
    change, _ = run(service.preview_weekday_hours(ADMIN, "doc-cardio", 5, [w(10, 14)]))
    result = run(service.apply(change, ADMIN, cancel_affected=True))
    assert [a.id for a in result.cancelled] == [outside.id]
    assert repo.notifications == [{"patient_id": PATIENT, "kind": "cancellation", "reference": outside.reference}]
    assert repo.audit[0]["actor_id"] == str(ADMIN.staff_id)
    # patient booking now follows the new hours
    friday = [s.starts_at.astimezone(at(11, 9).tzinfo).strftime("%H:%M")
              for s in run(scheduling.available_slots("doc-cardio", date(2026, 12, 11)))]
    assert friday[0] == "10:00" and friday[-1] == "13:30"


def test_day_off_by_setting_no_windows() -> None:
    service, _, scheduling = setup()
    change, _ = run(service.preview_weekday_hours(ADMIN, "doc-cardio", 5, []))
    run(service.apply(change, ADMIN, cancel_affected=False))
    assert run(scheduling.available_slots("doc-cardio", date(2026, 12, 11))) == []


def test_stale_preview_is_not_applied() -> None:
    service, _, scheduling = setup()
    change, affected = run(service.preview_weekday_hours(ADMIN, "doc-cardio", 5, [w(10, 14)]))
    assert affected == []
    late = run(scheduling.book(PATIENT, "doc-cardio", at(11, 16), "booked after preview")).appointment
    result = run(service.apply(change, ADMIN, cancel_affected=True))
    assert result.stale and not result.applied and [a.id for a in result.affected] == [late.id]
    assert late.id in {a.id for a in run(scheduling.upcoming_appointments(PATIENT))}  # untouched


def test_time_off_preview_apply_and_removal() -> None:
    service, repo, scheduling = setup()
    hit = run(scheduling.book(PATIENT, "doc-cardio", at(9, 10), "a")).appointment
    change, affected = run(service.preview_time_off(ADMIN, "doc-cardio", at(9, 0), at(10, 0), "leave", "Family"))
    assert [a.id for a in affected] == [hit.id]
    result = run(service.apply(change, ADMIN, cancel_affected=True))
    assert [a.id for a in result.cancelled] == [hit.id]
    assert run(scheduling.available_slots("doc-cardio", date(2026, 12, 9))) == []

    entry = run(service.upcoming_time_off("doc-cardio"))[0]
    removal, _ = run(service.preview_remove_time_off(ADMIN, "doc-cardio", entry.id))
    assert run(service.apply(removal, ADMIN, cancel_affected=False)).applied
    assert run(scheduling.available_slots("doc-cardio", date(2026, 12, 9)))  # slots are back
    assert [e["action"] for e in repo.audit] == ["time_off.create", "time_off.delete"]


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        (at(9, 12), at(9, 10), "end after it starts"),
        (at(1, 9), at(2, 9), "in the past"),
        (at(9, 0), at(9, 0).replace(year=2027, month=6), "at most 90 days"),
    ],
)
def test_invalid_time_off_is_rejected(start, end, message) -> None:
    service, _, _ = setup()
    with pytest.raises(ScheduleValidationError, match=message):
        run(service.preview_time_off(ADMIN, "doc-cardio", start, end, "leave", None))


def test_working_on_excludes_doctors_on_full_day_leave() -> None:
    service, _, _ = setup()
    before = {d.id for d, _ in run(service.working_on(date(2026, 12, 9)))}
    assert "doc-cardio" in before
    change, _ = run(service.preview_time_off(ADMIN, "doc-cardio", at(9, 0), at(10, 0), "leave", None))
    run(service.apply(change, ADMIN, cancel_affected=False))
    assert "doc-cardio" not in {d.id for d, _ in run(service.working_on(date(2026, 12, 9)))}
