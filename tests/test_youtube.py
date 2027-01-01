import logging
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest

from launch_radar.quota import QuotaExceededError, QuotaTracker
from launch_radar.youtube import Comment, YouTubeClient, parse_duration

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


def test_search_can_ask_for_newer_videos_only() -> None:
    sent: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.params.get("publishedAfter"))
        return httpx.Response(200, json={})

    client = _mock_client(handler, QuotaTracker())
    client.search_videos("x")
    india = timezone(timedelta(hours=5, minutes=30))
    client.search_videos("x", published_after=datetime(2027, 1, 15, 5, 30, tzinfo=india))
    assert sent == [None, "2027-01-15T00:00:00Z"]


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


# --- comments --------------------------------------------------------------


def _thread(comment_id: str, text: str = "Great camera", likes: int = 3) -> dict[str, Any]:
    """A commentThreads.list item, including the author fields we must not keep."""
    return {
        "id": comment_id,
        "snippet": {
            "videoId": "vid",
            "topLevelComment": {
                "id": comment_id,
                "snippet": {
                    "textDisplay": text,
                    "likeCount": likes,
                    "publishedAt": "2026-09-21T08:00:00Z",
                    "authorDisplayName": "Some Person",
                    "authorChannelId": {"value": "UC-secret"},
                    "authorProfileImageUrl": "https://example.com/me.jpg",
                },
            },
        },
    }


def _error(status: int, reason: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": status, "errors": [{"reason": reason}]}})


def _comments_client(
    respond: Handler, quota: QuotaTracker, seen: list[httpx.Request] | None = None
) -> YouTubeClient:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/commentThreads")
        if seen is not None:
            seen.append(request)
        return respond(request)

    return _mock_client(handler, quota)


def _ok(*items: dict[str, Any]) -> Handler:
    return lambda _request: httpx.Response(200, json={"items": list(items)})


def test_comments_maps_fields_and_sends_right_params() -> None:
    quota = QuotaTracker()
    seen: list[httpx.Request] = []
    result = _comments_client(_ok(_thread("c1")), quota, seen).get_comments("vid")

    assert result.status == "ok"
    assert result.comments == [
        Comment("c1", "vid", "Great camera", 3, "2026-09-21T08:00:00Z")
    ]
    params = seen[0].url.params
    assert params["videoId"] == "vid"
    assert params["part"] == "snippet"
    assert params["maxResults"] == "100"
    assert params["order"] == "relevance"
    assert params["textFormat"] == "plainText"
    assert quota.units_used == 1


def test_comments_never_keep_author_identity() -> None:
    assert {f for f in Comment.__dataclass_fields__ if "author" in f} == set()
    result = _comments_client(_ok(_thread("c1")), QuotaTracker()).get_comments("vid")
    stored = repr(result)
    assert "Some Person" not in stored
    assert "UC-secret" not in stored


def test_comments_disabled_gives_disabled_status_and_still_charges() -> None:
    quota = QuotaTracker()
    result = _comments_client(lambda _r: _error(403, "commentsDisabled"), quota).get_comments("vid")
    assert (result.status, result.comments) == ("disabled", [])
    assert quota.units_used == 1


def test_comments_missing_video_gives_not_found() -> None:
    client = _comments_client(lambda _r: _error(404, "videoNotFound"), QuotaTracker())
    assert client.get_comments("vid").status == "not_found"


def test_comments_server_error_gives_error_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    client = _comments_client(lambda _r: httpx.Response(503), QuotaTracker())
    with caplog.at_level(logging.WARNING, logger="launch_radar.youtube"):
        result = client.get_comments("vid")
    assert result.status == "error"
    assert "Comments for vid failed: HTTP 503" in caplog.text


def test_comments_timeout_gives_error() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow", request=request)

    assert _comments_client(respond, QuotaTracker()).get_comments("vid").status == "error"


@pytest.mark.parametrize(
    "response",
    [_error(400, "keyInvalid"), _error(403, "quotaExceeded"), _error(403, "forbidden")],
)
def test_comments_errors_affecting_every_video_are_raised(response: httpx.Response) -> None:
    client = _comments_client(lambda _r: response, QuotaTracker())
    with pytest.raises(httpx.HTTPStatusError):
        client.get_comments("vid")


def test_comments_skips_and_logs_unparseable_item(caplog: pytest.LogCaptureFixture) -> None:
    broken = _thread("bad")
    del broken["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
    client = _comments_client(_ok(broken, _thread("good")), QuotaTracker())
    with caplog.at_level(logging.WARNING, logger="launch_radar.youtube"):
        result = client.get_comments("vid")
    assert [c.comment_id for c in result.comments] == ["good"]
    assert "Skipping a comment on vid" in caplog.text


def test_comments_empty_response_is_ok_with_no_comments() -> None:
    result = _comments_client(_ok(), QuotaTracker()).get_comments("vid")
    assert (result.status, result.comments) == ("ok", [])


@pytest.mark.parametrize("max_results", [0, 101])
def test_comments_rejects_bad_max_results_without_charging(max_results: int) -> None:
    quota = QuotaTracker()
    with pytest.raises(ValueError, match="max_results"):
        _comments_client(_ok(), quota).get_comments("vid", max_results=max_results)
    assert quota.units_used == 0


def test_comments_stop_before_request_when_quota_is_exhausted() -> None:
    seen: list[httpx.Request] = []
    with pytest.raises(QuotaExceededError):
        _comments_client(_ok(), QuotaTracker(unit_limit=0), seen).get_comments("vid")
    assert seen == []


# --- the API key never appears in a URL --------------------------------------

SECRET = "AIzaSECRET-TEST-KEY-0000000000000000000"


def _recording_client(seen: list[httpx.Request], status: int = 200) -> YouTubeClient:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json={"items": []})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return YouTubeClient(SECRET, QuotaTracker(), http)


def test_every_request_sends_the_key_in_the_header_not_the_url() -> None:
    seen: list[httpx.Request] = []
    client = _recording_client(seen)
    client.search_videos("phone")
    client.get_video_details(["abc"])
    client.get_comments("abc")

    assert [r.url.path.rsplit("/", 1)[-1] for r in seen] == ["search", "videos", "commentThreads"]
    for request in seen:
        assert request.headers["X-goog-api-key"] == SECRET
        assert "key" not in request.url.params
        assert SECRET not in str(request.url)


@pytest.mark.parametrize("status", [400, 403, 500])
def test_error_messages_do_not_contain_the_key(status: int) -> None:
    with pytest.raises(httpx.HTTPStatusError) as caught:
        _recording_client([], status).search_videos("phone")
    assert SECRET not in str(caught.value)
    assert SECRET not in repr(caught.value)


# --- comments by ID ------------------------------------------------------------------


def _by_id(comment_id: str, text: str = "Great camera") -> dict[str, Any]:
    return {
        "id": comment_id,
        "snippet": {
            "textDisplay": text,
            "likeCount": 3,
            "publishedAt": "2026-09-21T08:00:00Z",
            "updatedAt": "2026-09-22T08:00:00Z",
            "authorDisplayName": "Some Person",
        },
    }


def _by_id_client(
    quota: QuotaTracker,
    requested: list[list[str]],
    gone: frozenset[str] = frozenset(),
    strict: bool = False,
) -> YouTubeClient:
    """Answers /comments. Missing IDs are left out or, if `strict`, give a 404."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/comments")
        ids = request.url.params["id"].split(",")
        requested.append(ids)
        assert quota.units_used == len(requested)  # charged before the request
        if strict and gone & set(ids):
            return _error(404, "commentNotFound")
        return httpx.Response(200, json={"items": [_by_id(i) for i in ids if i not in gone]})

    return _mock_client(handler, quota)


def test_comments_by_id_maps_fields_and_never_asks_for_the_author() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"items": [_by_id("c1")]})

    found = _mock_client(handler, QuotaTracker()).get_comments_by_id({"c1": "vid"})
    assert found.comments == [Comment("c1", "vid", "Great camera", 3, "2026-09-21T08:00:00Z")]
    assert found.updated_at == {"c1": "2026-09-22T08:00:00Z"}
    assert found.failed == []
    assert "Some Person" not in repr(found)
    params = seen[0].url.params
    assert params["textFormat"] == "plainText"
    assert params["fields"].startswith("items(") and "author" not in params["fields"]
    assert "maxResults" not in params  # not allowed together with id


def test_comments_by_id_sends_batches_of_fifty() -> None:
    quota, requested = QuotaTracker(), list[list[str]]()
    ids = {f"c{i}": "vid" for i in range(120)}
    found = _by_id_client(quota, requested, frozenset({"c7"})).get_comments_by_id(ids)
    assert [len(batch) for batch in requested] == [50, 50, 20]
    assert quota.calls == {"comments.list": 3}
    assert len(found.comments) == 119 and found.failed == []


def test_comments_by_id_halves_a_batch_rejected_for_a_deleted_comment() -> None:
    quota, requested = QuotaTracker(), list[list[str]]()
    ids = {f"c{i}": "vid" for i in range(8)}
    client = _by_id_client(quota, requested, frozenset({"c5"}), strict=True)
    found = client.get_comments_by_id(ids)
    assert [c.comment_id for c in found.comments] == [f"c{i}" for i in range(8) if i != 5]
    assert found.failed == []
    assert quota.units_used == len(requested) == 7


def test_comments_by_id_failed_batch_does_not_stop_the_rest() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        ids = request.url.params["id"].split(",")
        if "c0" in ids:
            return httpx.Response(503)
        if "c50" in ids:
            raise httpx.ConnectTimeout("slow", request=request)
        return httpx.Response(200, json={"items": [_by_id(i) for i in ids]})

    ids = {f"c{i}": "vid" for i in range(101)}
    found = _mock_client(handler, QuotaTracker()).get_comments_by_id(ids)
    assert [c.comment_id for c in found.comments] == ["c100"]
    assert found.failed == [f"c{i}" for i in range(100)]


def test_comments_by_id_skips_unparseable_items() -> None:
    items = [{"id": "c1", "snippet": {}}, _by_id("unknown"), _by_id("c2"), "nonsense"]
    client = _mock_client(
        lambda _r: httpx.Response(200, json={"items": items}), QuotaTracker()
    )
    found = client.get_comments_by_id({"c1": "vid", "c2": "vid"})
    assert [c.comment_id for c in found.comments] == ["c2"]
    assert found.failed == ["c1"]


def test_comments_by_id_raises_for_a_bad_key_and_stops_without_quota() -> None:
    client = _mock_client(lambda _r: _error(400, "keyInvalid"), QuotaTracker())
    with pytest.raises(httpx.HTTPStatusError):
        client.get_comments_by_id({"c1": "vid"})
    requested: list[list[str]] = []
    with pytest.raises(QuotaExceededError):
        _by_id_client(QuotaTracker(unit_limit=0), requested).get_comments_by_id({"c1": "v"})
    assert requested == []
