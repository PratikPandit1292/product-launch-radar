"""The 28-day monitoring window of a product (FR-01, FR-21, ADR-0005).

Day 1 is the launch date and day 28 is the last day, even when monitoring starts late. Dates
are the laptop's own calendar days, because a launch date is one too.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

WINDOW_DAYS = 28

Phase = Literal["upcoming", "open", "over"]


@dataclass(frozen=True)
class Window:
    start: date
    end: date  # the last day, included

    @classmethod
    def from_launch(cls, launch: date) -> Window:
        return cls(launch, launch + timedelta(days=WINDOW_DAYS - 1))

    def phase(self, today: date) -> Phase:
        if today < self.start:
            return "upcoming"
        return "open" if today <= self.end else "over"

    def day(self, today: date) -> int:
        """Which day of the window it is: 1 on the launch date."""
        return (today - self.start).days + 1


@dataclass(frozen=True)
class WatchedProduct:
    """A saved product. Without a launch date it has no window and can always be collected."""

    name: str
    keywords: tuple[str, ...] = ()
    window: Window | None = None
    completed: bool = False
