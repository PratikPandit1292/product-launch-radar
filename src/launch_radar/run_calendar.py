"""Which days of the 28-day window have a collection run or a report (D11, FR-18).

Only date rules: no database, no network, no clock. A planned day that was missed stays due
until it is done or the next planned day replaces it, so after a week with the laptop off there
is one catch-up run, not seven. A failed run does not count as done, so it stays due as well.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from launch_radar.window import Window

# Days of the window, with day 1 the launch date. Every report day is a collection day too, so
# a report never rests on old data.
COLLECTION_DAYS = (1, 2, 3, 4, 5, 6, 7, 9, 11, 14, 16, 18, 21, 25, 28)
REPORT_DAYS = (7, 14, 21, 28)  # the last one is the final report
LATE_REPORT_DAYS = 7  # how long after the window the final report may still be written


def collection_due(window: Window, today: date, last_run: datetime | None) -> int | None:
    """The planned day whose collection run is still to do, or None.

    `last_run` is when the newest good monitoring run started. Nothing is collected outside the
    window, not even a missed day 28 (ADR-0005).
    """
    if window.phase(today) != "open":
        return None
    return _still_to_do(COLLECTION_DAYS, window, today, last_run)


def report_due(window: Window, today: date, last_report: datetime | None) -> int | None:
    """The planned day whose report is still to do, or None.

    `last_report` is when the newest report was written. Unlike a collection run, a missed
    final report is still written up to `LATE_REPORT_DAYS` after the window, from saved data.
    """
    if today > window.end + timedelta(days=LATE_REPORT_DAYS):
        return None
    return _still_to_do(REPORT_DAYS, window, today, last_report)


def _still_to_do(
    days: tuple[int, ...], window: Window, today: date, last: datetime | None
) -> int | None:
    """The newest planned day up to today, unless `last` is on or after it."""
    planned = max((day for day in days if day <= window.day(today)), default=None)
    if planned is None:
        return None
    # Saved times are in UTC, but the window counts the laptop's own days (see `window`).
    if last is not None and window.day(last.astimezone().date()) >= planned:
        return None
    return planned
