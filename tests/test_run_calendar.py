from datetime import UTC, date, datetime, timedelta

import pytest

from launch_radar.run_calendar import (
    COLLECTION_DAYS,
    REPORT_DAYS,
    collection_due,
    report_due,
)
from launch_radar.window import WINDOW_DAYS, Window

WINDOW = Window.from_launch(date(2027, 1, 15))


def day(number: int) -> date:
    return WINDOW.start + timedelta(days=number - 1)


def evening(number: int) -> datetime:
    """19:00 on this computer on that day of the window, in UTC as the database gives it."""
    d = day(number)
    return datetime(d.year, d.month, d.day, 19).astimezone(UTC)


def test_the_plan_follows_d11() -> None:
    weeks = [[d for d in COLLECTION_DAYS if (d - 1) // 7 == week] for week in range(4)]
    assert [len(week) for week in weeks] == [7, 3, 3, 2]
    gaps = [b - a for a, b in zip(COLLECTION_DAYS, COLLECTION_DAYS[1:], strict=False) if b <= 21]
    assert max(gaps) <= 3
    assert REPORT_DAYS[-1] == COLLECTION_DAYS[-1] == WINDOW_DAYS


def test_every_report_day_is_a_collection_day() -> None:
    assert set(REPORT_DAYS) <= set(COLLECTION_DAYS)


def test_a_laptop_that_is_always_on_runs_on_exactly_the_planned_days() -> None:
    collected: list[int] = []
    reported: list[int] = []
    for number in range(-3, 45):
        last_run = evening(collected[-1]) if collected else None
        last_report = evening(reported[-1]) if reported else None
        if collection_due(WINDOW, day(number), last_run) is not None:
            collected.append(number)
        if report_due(WINDOW, day(number), last_report) is not None:
            reported.append(number)
    assert tuple(collected) == COLLECTION_DAYS
    assert tuple(reported) == REPORT_DAYS


def test_a_second_start_on_the_same_day_has_nothing_to_do() -> None:
    assert collection_due(WINDOW, day(3), evening(3)) is None
    assert report_due(WINDOW, day(7), evening(7)) is None


def test_a_week_with_the_laptop_off_gives_one_catch_up_run() -> None:
    assert collection_due(WINDOW, day(10), evening(3)) == 9
    assert collection_due(WINDOW, day(10), evening(10)) is None
    assert collection_due(WINDOW, day(11), evening(10)) == 11  # then the plan goes on


def test_a_missed_report_is_written_later() -> None:
    assert report_due(WINDOW, day(9), None) == 7
    assert report_due(WINDOW, day(13), evening(9)) is None


def test_monitoring_that_starts_late_collects_at_once() -> None:
    assert collection_due(WINDOW, day(20), None) == 18


def test_a_look_at_the_product_before_its_launch_does_not_count() -> None:
    assert collection_due(WINDOW, day(1), evening(-2)) == 1


@pytest.mark.parametrize("number", [0, 29])
def test_nothing_is_collected_outside_the_window(number: int) -> None:
    assert collection_due(WINDOW, day(number), None) is None


def test_the_final_report_may_be_up_to_7_days_late() -> None:
    assert report_due(WINDOW, day(35), evening(21)) == 28
    assert report_due(WINDOW, day(36), evening(21)) is None


@pytest.mark.parametrize("hour", [0, 2, 23])
def test_a_run_counts_for_the_laptops_own_day_not_the_utc_day(hour: int) -> None:
    d = day(5)
    started = datetime(d.year, d.month, d.day, hour).astimezone(UTC)
    assert collection_due(WINDOW, day(5), started) is None
    assert collection_due(WINDOW, day(6), started) == 6
