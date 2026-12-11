"""Tracks YouTube Data API quota so a run never overspends the daily limit."""

from __future__ import annotations

from dataclasses import dataclass, field

# Official quota cost (in units) of each YouTube Data API method we use.
COSTS: dict[str, int] = {
    "search.list": 100,
    "videos.list": 1,
    "commentThreads.list": 1,
}

DEFAULT_DAILY_LIMIT = 10_000


class QuotaExceededError(RuntimeError):
    """Raised when a call would push usage over the budget."""


@dataclass
class QuotaTracker:
    """Counts quota units spent. Call charge() before every API request."""

    budget: int = DEFAULT_DAILY_LIMIT
    used: int = 0
    calls: dict[str, int] = field(default_factory=dict)

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def charge(self, method: str) -> None:
        cost = COSTS.get(method)
        if cost is None:
            raise ValueError(f"Unknown API method: {method}")
        if self.used + cost > self.budget:
            raise QuotaExceededError(
                f"{method} costs {cost} units but only {self.remaining} remain"
            )
        self.used += cost
        self.calls[method] = self.calls.get(method, 0) + 1
