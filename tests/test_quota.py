import logging

import pytest

from launch_radar.quota import (
    SEARCH_CALL_LIMIT,
    UNIT_LIMIT,
    QuotaExceededError,
    QuotaTracker,
)


def test_defaults_match_nfr_03() -> None:
    tracker = QuotaTracker()
    assert (tracker.search_limit, tracker.unit_limit) == (80, 8_000)
    assert (SEARCH_CALL_LIMIT, UNIT_LIMIT) == (80, 8_000)


def test_search_and_units_are_counted_separately() -> None:
    tracker = QuotaTracker()
    tracker.charge("search.list")
    tracker.charge("videos.list")
    tracker.charge("commentThreads.list")
    assert tracker.search_calls_used == 1
    assert tracker.units_used == 2
    assert tracker.search_calls_remaining == 79
    assert tracker.units_remaining == 7_998
    assert tracker.calls == {"search.list": 1, "videos.list": 1, "commentThreads.list": 1}


def test_comments_by_id_cost_one_unit() -> None:
    tracker = QuotaTracker()
    tracker.charge("comments.list")
    assert tracker.units_used == 1


def test_search_limit_is_enforced_without_recording() -> None:
    tracker = QuotaTracker(search_limit=1)
    tracker.charge("search.list")
    with pytest.raises(QuotaExceededError, match="search calls"):
        tracker.charge("search.list")
    assert tracker.search_calls_used == 1
    assert tracker.calls == {"search.list": 1}


def test_unit_limit_is_enforced_without_recording() -> None:
    tracker = QuotaTracker(unit_limit=1)
    tracker.charge("videos.list")
    with pytest.raises(QuotaExceededError, match="units"):
        tracker.charge("commentThreads.list")
    assert tracker.units_used == 1
    assert tracker.calls == {"videos.list": 1}


def test_exhausted_units_do_not_block_search() -> None:
    tracker = QuotaTracker(unit_limit=0)
    tracker.charge("search.list")
    assert tracker.search_calls_used == 1


def test_unknown_method_is_rejected() -> None:
    tracker = QuotaTracker()
    with pytest.raises(ValueError, match="Unknown API method"):
        tracker.charge("playlists.list")
    assert tracker.calls == {}


def test_ensure_can_afford_allows_exactly_the_limit() -> None:
    QuotaTracker(search_limit=5, unit_limit=50).ensure_can_afford(search_calls=5, units=50)


@pytest.mark.parametrize(
    ("search_calls", "units", "message"),
    [(6, 0, "search calls"), (0, 51, "units")],
)
def test_ensure_can_afford_refuses_one_past_either_limit(
    search_calls: int, units: int, message: str
) -> None:
    tracker = QuotaTracker(search_limit=5, unit_limit=50)
    with pytest.raises(QuotaExceededError, match=message):
        tracker.ensure_can_afford(search_calls=search_calls, units=units)


def test_ensure_can_afford_counts_usage_so_far() -> None:
    tracker = QuotaTracker(search_limit=2)
    tracker.charge("search.list")
    with pytest.raises(QuotaExceededError):
        tracker.ensure_can_afford(search_calls=2)


def test_ensure_can_afford_rejects_negative_usage() -> None:
    with pytest.raises(ValueError, match="negative"):
        QuotaTracker().ensure_can_afford(units=-1)


def test_log_summary_reports_both_counters(caplog: pytest.LogCaptureFixture) -> None:
    tracker = QuotaTracker()
    tracker.charge("search.list")
    tracker.charge("videos.list")
    with caplog.at_level(logging.INFO, logger="launch_radar.quota"):
        tracker.log_summary()
    assert "search calls 1/80, units 1/8000" in caplog.text
