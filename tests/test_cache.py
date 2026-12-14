import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from launch_radar.cache import JsonCache
from launch_radar.transcripts import Transcript, TranscriptResult, TranscriptStatus
from launch_radar.youtube import Comment, CommentsResult, CommentsStatus, VideoDetails

VID = "Ab12Cd34Ef5"  # 11 characters, like a real YouTube ID
OTHER = "Zz98Yy76Xx5"
START = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)


class FakeClock:
    """A clock the tests can move forward, so purge tests don't wait 30 days."""

    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def cache(tmp_path: Path, clock: FakeClock) -> JsonCache:
    return JsonCache(tmp_path / "cache", clock)


def details(video_id: str = VID) -> VideoDetails:
    return VideoDetails(
        video_id=video_id,
        title="iPhone 17 review",
        description="Full review #ad",
        channel_title="TechChannel",
        published_at="2026-09-20T10:00:00Z",
        duration_s=750,
        views=1000,
        likes=None,
        comment_count=7,
    )


def comments(status: CommentsStatus = "ok") -> CommentsResult:
    items = [Comment("c1", VID, "Great camera", 3, "2026-09-21T08:00:00Z")]
    return CommentsResult(VID, status, items if status == "ok" else [])


def transcript(status: TranscriptStatus = "ok") -> TranscriptResult:
    text = Transcript(VID, "hi", "auto", "कैमरा बहुत अच्छा है") if status == "ok" else None
    return TranscriptResult(VID, status, text)


# --- save then load gives the same thing back ------------------------------


def test_video_details_round_trip(cache: JsonCache) -> None:
    cache.save_video_details(details())
    cached = cache.load_video_details(VID)
    assert cached is not None
    assert cached.value == details()
    assert cached.fetched_at == START


def test_comments_round_trip(cache: JsonCache) -> None:
    assert cache.save_comments(comments()) is True
    cached = cache.load_comments(VID)
    assert cached is not None
    assert cached.value == comments()


def test_transcript_round_trip_keeps_hindi_readable(cache: JsonCache, tmp_path: Path) -> None:
    assert cache.save_transcript(transcript()) is True
    cached = cache.load_transcript(VID)
    assert cached is not None
    assert cached.value == transcript()
    raw = (tmp_path / "cache" / "transcripts" / f"{VID}.json").read_text(encoding="utf-8")
    assert "कैमरा" in raw  # stored as readable text, not \u escapes


def test_kinds_are_stored_separately(cache: JsonCache) -> None:
    cache.save_video_details(details())
    assert cache.load_comments(VID) is None
    assert cache.load_transcript(VID) is None


def test_saving_again_replaces_the_old_file(cache: JsonCache, clock: FakeClock) -> None:
    cache.save_video_details(details())
    clock.now = START + timedelta(days=2)
    cache.save_video_details(details())
    cached = cache.load_video_details(VID)
    assert cached is not None
    assert cached.fetched_at == START + timedelta(days=2)


def test_not_cached_gives_none(cache: JsonCache) -> None:
    assert cache.load_video_details(OTHER) is None


# --- which results are cached ---------------------------------------------


@pytest.mark.parametrize(
    ("status", "saved"), [("disabled", True), ("not_found", True), ("error", False)]
)
def test_comment_statuses(cache: JsonCache, status: CommentsStatus, saved: bool) -> None:
    assert cache.save_comments(comments(status)) is saved
    assert (cache.load_comments(VID) is not None) is saved


@pytest.mark.parametrize(
    ("status", "saved"), [("no_captions", True), ("blocked", False), ("error", False)]
)
def test_transcript_statuses(cache: JsonCache, status: TranscriptStatus, saved: bool) -> None:
    assert cache.save_transcript(transcript(status)) is saved
    loaded = cache.load_transcript(VID)
    assert (loaded is not None) is saved
    if loaded is not None:
        assert loaded.value == transcript(status)


# --- privacy and safety ----------------------------------------------------


def test_no_commenter_identity_in_saved_files(cache: JsonCache, tmp_path: Path) -> None:
    cache.save_comments(comments())
    raw = (tmp_path / "cache" / "comments" / f"{VID}.json").read_text(encoding="utf-8")
    assert "author" not in raw.lower()


@pytest.mark.parametrize("bad_id", ["../../secret", "short", "has space!!", "a/b/c/d/e/f"])
def test_bad_video_ids_are_rejected(cache: JsonCache, bad_id: str) -> None:
    with pytest.raises(ValueError, match="Invalid YouTube video ID"):
        cache.save_video_details(details(bad_id))
    with pytest.raises(ValueError, match="Invalid YouTube video ID"):
        cache.load_transcript(bad_id)


def test_no_temporary_file_left_after_saving(cache: JsonCache, tmp_path: Path) -> None:
    cache.save_video_details(details())
    assert list((tmp_path / "cache" / "videos").iterdir()) == [
        tmp_path / "cache" / "videos" / f"{VID}.json"
    ]


@pytest.mark.parametrize(
    "content",
    ["{not json", "[]", '{"schema": 1}', '{"schema": 1, "fetched_at": "x", "data": {}}'],
)
def test_unreadable_file_counts_as_not_cached(
    cache: JsonCache, tmp_path: Path, content: str, caplog: pytest.LogCaptureFixture
) -> None:
    folder = tmp_path / "cache" / "videos"
    folder.mkdir(parents=True)
    (folder / f"{VID}.json").write_text(content, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="launch_radar.cache"):
        assert cache.load_video_details(VID) is None
    assert "Ignoring unreadable cache file" in caplog.text


def test_unknown_status_in_file_counts_as_not_cached(cache: JsonCache, tmp_path: Path) -> None:
    cache.save_comments(comments())
    path = tmp_path / "cache" / "comments" / f"{VID}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["data"]["status"] = "weird"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert cache.load_comments(VID) is None


def test_old_format_counts_as_not_cached(cache: JsonCache, tmp_path: Path) -> None:
    cache.save_video_details(details())
    path = tmp_path / "cache" / "videos" / f"{VID}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["schema"] = 0
    path.write_text(json.dumps(record), encoding="utf-8")
    assert cache.load_video_details(VID) is None


# --- 30-day clean-up (NFR-07) ----------------------------------------------


def test_purge_deletes_only_old_files(cache: JsonCache, clock: FakeClock) -> None:
    cache.save_video_details(details(VID))  # fetched at START
    cache.save_transcript(transcript())  # fetched at START
    clock.now = START + timedelta(days=20)
    cache.save_video_details(details(OTHER))  # fetched 20 days later

    clock.now = START + timedelta(days=31)
    assert cache.purge_older_than(30) == 2
    assert cache.load_video_details(VID) is None
    assert cache.load_transcript(VID) is None
    assert cache.load_video_details(OTHER) is not None


def test_purge_keeps_files_exactly_at_the_limit(cache: JsonCache, clock: FakeClock) -> None:
    cache.save_video_details(details())
    clock.now = START + timedelta(days=30)
    assert cache.purge_older_than(30) == 0


def test_purge_removes_unreadable_files_and_leftovers(cache: JsonCache, tmp_path: Path) -> None:
    folder = tmp_path / "cache" / "comments"
    folder.mkdir(parents=True)
    (folder / f"{VID}.json").write_text("{broken", encoding="utf-8")
    (folder / f"{OTHER}.json.tmp").write_text("half written", encoding="utf-8")
    assert cache.purge_older_than(30) == 2
    assert list(folder.iterdir()) == []


def test_purge_on_empty_cache_does_nothing(cache: JsonCache) -> None:
    assert cache.purge_older_than() == 0


def test_purge_rejects_negative_days(cache: JsonCache) -> None:
    with pytest.raises(ValueError, match="negative"):
        cache.purge_older_than(-1)
