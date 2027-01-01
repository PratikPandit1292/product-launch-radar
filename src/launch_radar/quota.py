"""Tracks YouTube Data API quota so a run never overspends the daily limits (NFR-03).

YouTube meters search separately: `search.list` has its own bucket of daily calls and
does not use up the shared unit allowance. We keep one counter for each.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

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


class QuotaExceededError(RuntimeError):
    """Raised when a call or a planned run would go over a quota limit."""


@dataclass
class QuotaTracker:
    """Counts search calls and units spent. Call charge() before every API request."""

    search_limit: int = SEARCH_CALL_LIMIT
    unit_limit: int = UNIT_LIMIT
    search_calls_used: int = 0
    units_used: int = 0
    calls: dict[str, int] = field(default_factory=dict)

    @property
    def search_calls_remaining(self) -> int:
        return self.search_limit - self.search_calls_used

    @property
    def units_remaining(self) -> int:
        return self.unit_limit - self.units_used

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
                f"{self.search_calls_remaining} of {self.search_limit} remain"
            )
        if units > self.units_remaining:
            raise QuotaExceededError(
                f"Need {units} units but only {self.units_remaining} of {self.unit_limit} remain"
            )

    def log_summary(self) -> None:
        """Log both counters, for the end of a run."""
        logger.info(
            "Quota used: search calls %d/%d, units %d/%d",
            self.search_calls_used,
            self.search_limit,
            self.units_used,
            self.unit_limit,
        )
