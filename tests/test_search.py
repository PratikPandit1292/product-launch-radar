import logging
from typing import Any

import httpx
import pytest

from launch_radar.quota import QuotaExceededError, QuotaTracker
from launch_radar.search import MAX_QUERIES, build_queries, collect_videos
from launch_radar.youtube import YouTubeClient

# --- build_queries ---------------------------------------------------------


def test_builds_four_template_queries() -> None:
    assert build_queries("iPhone 17") == [
        "iPhone 17 review",
        "iPhone 17 unboxing",
        "iPhone 17 first impressions",
        "iPhone 17 review hindi",
    ]


def test_keywords_are_added_after_templates() -> None:
    queries = build_queries("iPhone 17", ["camera", "battery"])
    assert queries[4:] == ["iPhone 17 camera", "iPhone 17 battery"]


def test_cleans_spaces_and_removes_duplicates_ignoring_case() -> None:
    queries = build_queries("  iPhone   17 ", ["Review", "  camera  ", "CAMERA", "   "])
    assert queries == [
        "iPhone 17 review",
        "iPhone 17 unboxing",
        "iPhone 17 first impressions",
        "iPhone 17 review hindi",
        "iPhone 17 camera",
    ]


def test_caps_queries_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    keywords = [f"kw{i}" for i in range(6)]
    with caplog.at_level(logging.WARNING, logger="launch_radar.search"):
        queries = build_queries("Car X", keywords)
    assert len(queries) == MAX_QUERIES == 8
    assert queries[-1] == "Car X kw3"
    assert "Dropping 2 extra" in caplog.text


@pytest.mark.parametrize("name", ["", "   "])
def test_empty_product_name_is_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="empty"):
        build_queries(name)


# --- collect_videos --------------------------------------------------------


def _item(video_id: str) -> dict[str, Any]:
    return {
        "id": {"videoId": video_id},
        "snippet": {
            "title": f"Video {video_id}",
            "channelTitle": "Channel",
            "publishedAt": "2026-09-20T10:00:00Z",
        },
    }


def _client(
    results: dict[str, list[str]],
    quota: QuotaTracker,
    queries_seen: list[str] | None = None,
    status: dict[str, int] | None = None,
) -> YouTubeClient:
    """Answers each search query with the video IDs in `results` (or a status code)."""

    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.params["q"]
        if queries_seen is not None:
            queries_seen.append(query)
        if status and query in status:
            return httpx.Response(status[query], json={})
        return httpx.Response(200, json={"items": [_item(i) for i in results.get(query, [])]})

    return YouTubeClient("fake-key", quota, httpx.Client(transport=httpx.MockTransport(handler)))


def test_known_videos_are_left_out_before_the_limit() -> None:
    client = _client({REVIEW: ["a", "b", "c", "d"]}, QuotaTracker())
    hits = collect_videos(client, "P", max_videos=2, known={"a", "c"})
    assert [h.video_id for h in hits] == ["b", "d"]


REVIEW, UNBOXING, FIRST, HINDI = build_queries("P")


def test_client_exposes_the_tracker_it_charges() -> None:
    quota = QuotaTracker()
    assert _client({}, quota).quota is quota


def test_video_found_by_two_queries_is_kept_once() -> None:
    client = _client({REVIEW: ["a", "b"], UNBOXING: ["b", "c"]}, QuotaTracker())
    assert [v.video_id for v in collect_videos(client, "P")] == ["a", "b", "c"]


def test_results_are_merged_round_robin() -> None:
    results = {REVIEW: ["r1", "r2"], UNBOXING: ["u1", "u2"], HINDI: ["h1"]}
    videos = collect_videos(_client(results, QuotaTracker()), "P")
    assert [v.video_id for v in videos] == ["r1", "u1", "h1", "r2", "u2"]


def test_stops_at_max_videos_keeping_the_mix() -> None:
    results = {q: [f"{q}-{i}" for i in range(50)] for q in (REVIEW, UNBOXING, FIRST, HINDI)}
    videos = collect_videos(_client(results, QuotaTracker()), "P")
    assert len(videos) == 50
    assert {v.video_id for v in videos[:4]} == {f"{q}-0" for q in results}


def test_charges_one_search_call_per_query() -> None:
    quota = QuotaTracker()
    seen: list[str] = []
    collect_videos(_client({}, quota, seen), "P", ["camera"])
    assert seen == [REVIEW, UNBOXING, FIRST, HINDI, "P camera"]
    assert quota.search_calls_used == 5


def test_refuses_to_start_without_enough_search_budget() -> None:
    quota = QuotaTracker(search_limit=3)
    seen: list[str] = []
    with pytest.raises(QuotaExceededError):
        collect_videos(_client({}, quota, seen), "P")
    assert seen == []
    assert quota.search_calls_used == 0


def test_server_error_on_one_query_is_logged_and_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _client({REVIEW: ["a"], HINDI: ["b"]}, QuotaTracker(), status={UNBOXING: 500})
    with caplog.at_level(logging.WARNING, logger="launch_radar.search"):
        videos = collect_videos(client, "P")
    assert [v.video_id for v in videos] == ["a", "b"]
    assert "Search failed for 'P unboxing'" in caplog.text


def test_timeout_on_one_query_is_skipped() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["q"] == REVIEW:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={"items": [_item("x")]})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    videos = collect_videos(YouTubeClient("fake-key", QuotaTracker(), http), "P")
    assert [v.video_id for v in videos] == ["x"]


def test_client_error_is_raised() -> None:
    client = _client({}, QuotaTracker(), status={REVIEW: 400})
    with pytest.raises(httpx.HTTPStatusError):
        collect_videos(client, "P")


def test_no_results_gives_empty_list() -> None:
    assert collect_videos(_client({}, QuotaTracker()), "P") == []


def test_logs_summary(caplog: pytest.LogCaptureFixture) -> None:
    client = _client({REVIEW: ["a", "b"], UNBOXING: ["b"]}, QuotaTracker())
    with caplog.at_level(logging.INFO, logger="launch_radar.search"):
        collect_videos(client, "P")
    assert "4/4 queries ok, 3 results, 1 duplicates removed, 2 videos kept" in caplog.text


def test_rejects_bad_max_videos() -> None:
    quota = QuotaTracker()
    with pytest.raises(ValueError, match="max_videos"):
        collect_videos(_client({}, quota), "P", max_videos=0)
    assert quota.search_calls_used == 0


def test_logged_search_failure_does_not_contain_the_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "AIzaSECRET-TEST-KEY-0000000000000000000"
    http = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(500)))
    client = YouTubeClient(secret, QuotaTracker(), http)
    with caplog.at_level(logging.WARNING, logger="launch_radar.search"):
        collect_videos(client, "P")
    assert "Search failed" in caplog.text
    assert secret not in caplog.text
