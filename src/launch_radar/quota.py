"""Tracks YouTube Data API quota so a run never overspends the daily limits (NFR-03).

YouTube meters search separately: `search.list` has its own bucket of daily calls and
does not use up the shared unit allowance. We keep one counter for each.

The limits are per day, and YouTube's day starts at midnight Pacific time. What earlier runs of
the day used comes from the run history in the database (`Store.quota_used_since`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

SEARCH_METHOD = "search.list"

# Unit cost of each non-search YouTube Data API method we use.
UNIT_COSTS: dict[str, int] = {
    "videos.list": 1,
    "commentThreads.list": 1,
    "comments.list": 1,
}

# Internal limits, kept below YouTube's defaults (100 searches, 10,000 units) as a margin.
SEARCH_CALL_LIMIT = 80
UNIT_LIMIT = 8_000

QUOTA_TIME_ZONE = ZoneInfo("America/Los_Angeles")


def quota_day_start(now: datetime) -> datetime:
    """When YouTube's counters were last reset: the latest midnight Pacific time."""
    local = now.astimezone(QUOTA_TIME_ZONE)
    return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(UTC)


class QuotaExceededError(RuntimeError):
    """Raised when a call or a planned run would go over a quota limit."""


@dataclass
class QuotaTracker:
    """Counts search calls and units spent. Call charge() before every API request.

    `*_used` is this run; `*_before` is what earlier runs of the same day used."""

    search_limit: int = SEARCH_CALL_LIMIT
    unit_limit: int = UNIT_LIMIT
    search_calls_used: int = 0
    units_used: int = 0
    calls: dict[str, int] = field(default_factory=dict)
    search_calls_before: int = 0
    units_before: int = 0

    @property
    def search_calls_remaining(self) -> int:
        return max(0, self.search_limit - self.search_calls_before - self.search_calls_used)

    @property
    def units_remaining(self) -> int:
        return max(0, self.unit_limit - self.units_before - self.units_used)

    def charge(self, method: str) -> None:
        """Record one call to `method`, or raise without recording if it would overspend."""
        if method == SEARCH_METHOD:
            self.ensure_can_afford(search_calls=1)
            self.search_calls_used += 1
        else:
            cost = UNIT_COSTS.get(method)
            if cost is None:
                raise ValueError(f"Unknown API method: {method}")
            self.ensure_can_afford(units=cost)
            self.units_used += cost
        self.calls[method] = self.calls.get(method, 0) + 1

    def ensure_can_afford(self, search_calls: int = 0, units: int = 0) -> None:
        """Raise QuotaExceededError if this much usage would break either limit.

        Use it before starting a run, with the run's estimated usage.
        """
        if search_calls < 0 or units < 0:
            raise ValueError("Planned usage cannot be negative")
        if search_calls > self.search_calls_remaining:
            raise QuotaExceededError(
                f"Need {search_calls} search calls but only "
                f"{self.search_calls_remaining} of {self.search_limit} remain today"
            )
        if units > self.units_remaining:
            raise QuotaExceededError(
                f"Need {units} units but only {self.units_remaining} of {self.unit_limit} "
                "remain today"
            )

    def log_summary(self) -> None:
        """Log both counters, for the end of a run: this run, and the day so far."""
        logger.info(
            "Quota used: %d search calls, %d units; today: search calls %d/%d, units %d/%d",
            self.search_calls_used,
            self.units_used,
            self.search_calls_before + self.search_calls_used,
            self.search_limit,
            self.units_before + self.units_used,
            self.unit_limit,
        )
