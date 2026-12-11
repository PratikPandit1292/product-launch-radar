import pytest

from launch_radar.quota import QuotaExceededError, QuotaTracker


def test_charge_adds_cost() -> None:
    tracker = QuotaTracker(budget=1000)
    tracker.charge("search.list")
    tracker.charge("videos.list")
    assert tracker.used == 101
    assert tracker.remaining == 899
    assert tracker.calls == {"search.list": 1, "videos.list": 1}


def test_charge_refuses_to_overspend() -> None:
    tracker = QuotaTracker(budget=150)
    tracker.charge("search.list")
    with pytest.raises(QuotaExceededError):
        tracker.charge("search.list")
    assert tracker.used == 100


def test_unknown_method_is_rejected() -> None:
    tracker = QuotaTracker()
    with pytest.raises(ValueError, match="Unknown API method"):
        tracker.charge("playlists.list")
