from datetime import date, datetime

from launch_radar.window import WINDOW_DAYS, Window

LAUNCH = date(2027, 1, 15)


def test_the_window_is_28_days_with_the_launch_date_as_day_1() -> None:
    window = Window.from_launch(LAUNCH)
    assert (window.start, window.end) == (LAUNCH, date(2027, 2, 11))
    assert (window.day(window.start), window.day(window.end)) == (1, WINDOW_DAYS)


def test_videos_count_from_7_days_before_the_launch() -> None:
    videos_from = Window.from_launch(LAUNCH).videos_from()
    assert videos_from == datetime(2027, 1, 8).astimezone()  # midnight on this computer


def test_phase_changes_the_day_before_launch_and_after_the_last_day() -> None:
    window = Window.from_launch(LAUNCH)
    days = [date(2027, 1, 14), LAUNCH, date(2027, 2, 11), date(2027, 2, 12)]
    assert [window.phase(day) for day in days] == ["upcoming", "open", "open", "over"]
