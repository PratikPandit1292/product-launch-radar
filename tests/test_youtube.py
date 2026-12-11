from typing import Any

import httpx
import pytest

from launch_radar.quota import QuotaExceededError, QuotaTracker
from launch_radar.youtube import YouTubeClient


def _client(payload: dict[str, Any], quota: QuotaTracker) -> YouTubeClient:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/search")
        return httpx.Response(200, json=payload)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return YouTubeClient("fake-key", quota, http)


def test_search_returns_hits_and_charges_quota() -> None:
    payload = {
        "items": [
            {
                "id": {"videoId": "abc123"},
                "snippet": {
                    "title": "iPhone review",
                    "channelTitle": "TechChannel",
                    "publishedAt": "2026-09-20T10:00:00Z",
                },
            }
        ]
    }
    quota = QuotaTracker()
    hits = _client(payload, quota).search_videos("iPhone 17 review")
    assert [hit.video_id for hit in hits] == ["abc123"]
    assert hits[0].title == "iPhone review"
    assert quota.search_calls_used == 1
    assert quota.units_used == 0


def test_search_with_no_items_returns_empty_list() -> None:
    assert _client({}, QuotaTracker()).search_videos("nothing") == []


def test_search_stops_when_quota_is_exhausted() -> None:
    quota = QuotaTracker(search_limit=0)
    with pytest.raises(QuotaExceededError):
        _client({}, quota).search_videos("anything")


def test_search_rejects_bad_max_results() -> None:
    quota = QuotaTracker()
    with pytest.raises(ValueError):
        _client({}, quota).search_videos("x", max_results=0)
    assert quota.search_calls_used == 0
