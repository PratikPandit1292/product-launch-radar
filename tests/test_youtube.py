import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from launch_radar.quota import QuotaExceededError, QuotaTracker
from launch_radar.youtube import YouTubeClient, parse_duration

Handler = Callable[[httpx.Request], httpx.Response]


def _mock_client(handler: Handler, quota: QuotaTracker) -> YouTubeClient:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return YouTubeClient("fake-key", quota, http)


def _client(payload: dict[str, Any], quota: QuotaTracker) -> YouTubeClient:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/search")
        return httpx.Response(200, json=payload)

    return _mock_client(handler, quota)


def _video_item(video_id: str, **stats: str) -> dict[str, Any]:
    return {
        "id": video_id,
        "snippet": {
            "title": f"Review {video_id}",
            "description": "Full review #ad",
            "channelTitle": "TechChannel",
            "publishedAt": "2026-09-20T10:00:00Z",
        },
        "contentDetails": {"duration": "PT12M30S"},
        "statistics": {"viewCount": "1000", **stats},
    }


def _details_client(
    quota: QuotaTracker,
    requested: list[list[str]],
    drop: frozenset[str] = frozenset(),
) -> YouTubeClient:
    """Answers /videos with one item per requested ID, except the IDs in `drop`."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/videos")
        assert request.url.params["part"] == "snippet,contentDetails,statistics"
        ids = request.url.params["id"].split(",")
        requested.append(ids)
        items = [_video_item(i, likeCount="50", commentCount="7") for i in ids if i not in drop]
        return httpx.Response(200, json={"items": items})

    return _mock_client(handler, quota)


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


@pytest.mark.parametrize(
    ("value", "seconds"),
    [("PT45S", 45), ("PT12M30S", 750), ("PT1H2M3S", 3723), ("P1DT2H", 93_600), ("P0D", 0)],
)
def test_parse_duration(value: str, seconds: int) -> None:
    assert parse_duration(value) == seconds


@pytest.mark.parametrize("value", ["", "P", "PT", "12:30", "PT5X", "1H"])
def test_parse_duration_rejects_invalid(value: str) -> None:
    with pytest.raises(ValueError, match="Invalid duration"):
        parse_duration(value)


def test_details_maps_every_field() -> None:
    quota = QuotaTracker()
    [video] = _details_client(quota, []).get_video_details(["abc"])
    assert video.video_id == "abc"
    assert video.title == "Review abc"
    assert video.description == "Full review #ad"
    assert video.channel_title == "TechChannel"
    assert video.published_at == "2026-09-20T10:00:00Z"
    assert video.duration_s == 750
    assert (video.views, video.likes, video.comment_count) == (1000, 50, 7)
    assert quota.units_used == 1
    assert quota.search_calls_used == 0


def test_details_hidden_statistics_become_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": [_video_item("abc")]})

    [video] = _mock_client(handler, QuotaTracker()).get_video_details(["abc"])
    assert video.likes is None
    assert video.comment_count is None


def test_details_skips_videos_youtube_does_not_return() -> None:
    client = _details_client(QuotaTracker(), [], drop=frozenset({"gone"}))
    videos = client.get_video_details(["a", "gone", "b"])
    assert [v.video_id for v in videos] == ["a", "b"]


def test_details_skips_and_logs_unparseable_item(caplog: pytest.LogCaptureFixture) -> None:
    broken = _video_item("bad")
    del broken["statistics"]["viewCount"]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": [broken, _video_item("ok")]})

    with caplog.at_level(logging.WARNING, logger="launch_radar.youtube"):
        videos = _mock_client(handler, QuotaTracker()).get_video_details(["bad", "ok"])
    assert [v.video_id for v in videos] == ["ok"]
    assert "Skipping video bad" in caplog.text


def test_details_batches_fifty_ids_per_request() -> None:
    quota = QuotaTracker()
    requested: list[list[str]] = []
    ids = [f"v{i}" for i in range(120)]
    videos = _details_client(quota, requested).get_video_details(ids)
    assert [len(batch) for batch in requested] == [50, 50, 20]
    assert [id_ for batch in requested for id_ in batch] == ids
    assert len(videos) == 120
    assert quota.units_used == 3


def test_details_removes_duplicates_before_batching() -> None:
    requested: list[list[str]] = []
    videos = _details_client(QuotaTracker(), requested).get_video_details(["a", "b", "a"])
    assert requested == [["a", "b"]]
    assert [v.video_id for v in videos] == ["a", "b"]


def test_details_with_no_ids_makes_no_request() -> None:
    quota = QuotaTracker()
    requested: list[list[str]] = []
    assert _details_client(quota, requested).get_video_details([]) == []
    assert requested == []
    assert quota.units_used == 0


def test_details_stops_when_quota_runs_out_mid_batch() -> None:
    quota = QuotaTracker(unit_limit=1)
    requested: list[list[str]] = []
    with pytest.raises(QuotaExceededError):
        _details_client(quota, requested).get_video_details([f"v{i}" for i in range(60)])
    assert len(requested) == 1
    assert quota.units_used == 1
