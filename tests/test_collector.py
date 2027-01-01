import itertools
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import Engine, select

from launch_radar.cache import JsonCache
from launch_radar.collector import (
    Collector,
    Plan,
    RunStore,
    failure_reason,
    grade,
    most_active,
    slugify,
)
from launch_radar.db import DatabaseError
from launch_radar.db.models import Comment as CommentRow
from launch_radar.db.models import Transcript as TranscriptRow
from launch_radar.db.store import FetchTimes, KnownVideo, Progress, Store
from launch_radar.quota import QuotaExceededError, QuotaTracker
from launch_radar.transcripts import Transcript, TranscriptResult, TranscriptStatus
from launch_radar.window import Window
from launch_radar.youtube import CommentsResult, CommentsStatus, VideoDetails, YouTubeClient

START = datetime(2026, 12, 14, 10, 30, tzinfo=UTC)


@dataclass
class FakeVideo:
    """How the fake YouTube and fake transcript provider behave for one video."""

    video_id: str  # 11 characters, like a real ID
    comment_count: int | None = 5
    comments: str = "ok"  # "ok", "disabled" or an HTTP status code like "500"
    transcript: TranscriptStatus = "ok"


@dataclass
class World:
    """Fake YouTube + fake transcripts, recording every request made."""

    videos: list[FakeVideo]
    requests: list[str] = field(default_factory=list)
    params: list[dict[str, str]] = field(default_factory=list)  # of each request
    transcript_calls: list[str] = field(default_factory=list)

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.rsplit("/", 1)[-1]
        self.requests.append(path)
        self.params.append(dict(request.url.params))
        if path == "search":
            items = [
                {
                    "id": {"videoId": v.video_id},
                    "snippet": {
                        "title": f"Video {v.video_id}",
                        "channelTitle": "Channel",
                        "publishedAt": "2026-12-01T00:00:00Z",
                    },
                }
                for v in self.videos
            ]
            return httpx.Response(200, json={"items": items})
        if path == "videos":
            wanted = request.url.params["id"].split(",")
            return httpx.Response(
                200, json={"items": [self._details(v) for v in self.videos if v.video_id in wanted]}
            )
        if path == "commentThreads":
            video = self._find(request.url.params["videoId"])
            if video.comments == "disabled":
                body = {"error": {"errors": [{"reason": "commentsDisabled"}]}}
                return httpx.Response(403, json=body)
            if video.comments != "ok":
                return httpx.Response(int(video.comments))
            return httpx.Response(200, json={"items": [self._thread(video.video_id)]})
        raise AssertionError(f"unexpected request {request.url}")

    def fetch(self, video_id: str) -> TranscriptResult:
        """The fake TranscriptProvider."""
        self.transcript_calls.append(video_id)
        status = self._find(video_id).transcript
        if status != "ok":
            return TranscriptResult(video_id, status)
        return TranscriptResult(video_id, "ok", Transcript(video_id, "en", "manual", "great"))

    def _find(self, video_id: str) -> FakeVideo:
        return next(v for v in self.videos if v.video_id == video_id)

    @staticmethod
    def _details(video: FakeVideo) -> dict[str, Any]:
        stats = {"viewCount": "100"}
        if video.comment_count is not None:
            stats["commentCount"] = str(video.comment_count)
        return {
            "id": video.video_id,
            "snippet": {
                "title": f"Video {video.video_id}",
                "description": "",
                "channelTitle": "Channel",
                "publishedAt": "2026-12-01T00:00:00Z",
            },
            "contentDetails": {"duration": "PT10M"},
            "statistics": stats,
        }

    @staticmethod
    def _thread(video_id: str) -> dict[str, Any]:
        return {
            "snippet": {
                "topLevelComment": {
                    "id": f"c-{video_id}",
                    "snippet": {
                        "textDisplay": "Nice phone",
                        "likeCount": 2,
                        "publishedAt": "2026-12-02T00:00:00Z",
                        "authorDisplayName": "Secret Person",
                        "authorChannelId": {"value": "UC-secret"},
                    },
                }
            }
        }


class FakeClock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now


@dataclass
class FakeStore:
    """Keeps what the collector saves. `world` shows what was requested before the purge."""

    world: World
    purged: dict[str, int] = field(default_factory=dict)  # what purge() reports
    fail_on: str = ""  # "purge", "save" or "everything"
    history: list[tuple[Any, ...]] = field(default_factory=list)
    saved: list[tuple[dict[str, Any], FetchTimes]] = field(default_factory=list)
    purge_calls: list[tuple[datetime, int]] = field(default_factory=list)  # time, requests so far

    def start_run(self, product: str, started_at: datetime, *, search_calls: int,
                  units: int) -> None:
        if self.fail_on == "everything":
            raise DatabaseError("database is down")
        self.history.append(("running", product, search_calls, units))

    def fail_run(self, product: str, started_at: datetime, finished_at: datetime, reason: str,
                 *, search_calls: int, units: int) -> None:
        if self.fail_on == "purge":
            raise DatabaseError("database is down")
        self.history.append(("failed", reason, search_calls, units))

    def load_progress(self, product: str, videos_from: datetime) -> Progress:
        return Progress(None, {})

    def save_run(self, record: dict[str, Any], fetched: FetchTimes) -> None:
        if self.fail_on == "save":
            raise DatabaseError("database is down")
        self.saved.append((record, fetched))

    def purge(self, now: datetime) -> dict[str, int]:
        self.purge_calls.append((now, len(self.world.requests)))
        if self.fail_on == "purge":
            raise DatabaseError("database is down")
        return self.purged


@dataclass
class Setup:
    world: World
    quota: QuotaTracker
    clock: FakeClock
    pauses: list[float]
    collector: Collector
    store: FakeStore  # unused when a test passes its own store


def make(
    tmp_path: Path,
    *videos: FakeVideo,
    quota: QuotaTracker | None = None,
    store: RunStore | None = None,
) -> Setup:
    world = World(list(videos))
    quota = quota or QuotaTracker()
    clock = FakeClock()
    pauses: list[float] = []
    client = YouTubeClient(
        "fake-key", quota, httpx.Client(transport=httpx.MockTransport(world.handler))
    )
    ticks = itertools.count()
    fake_store = FakeStore(world)
    collector = Collector(
        client,
        world,
        JsonCache(tmp_path / "cache", clock),
        runs_dir=tmp_path / "runs",
        clock=clock,
        sleep=pauses.append,
        timer=lambda: float(next(ticks)),
        store=store or fake_store,
    )
    return Setup(world, quota, clock, pauses, collector, fake_store)


def ids(n: int) -> list[str]:
    return [f"vid{i:08d}" for i in range(n)]


# --- happy path ------------------------------------------------------------


def test_full_run_grades_videos_and_writes_run_file(tmp_path: Path) -> None:
    a, b, c, d = ids(4)
    s = make(
        tmp_path,
        FakeVideo(a),  # comments ok + transcript ok -> full
        FakeVideo(b, comments="disabled"),  # transcript only -> partial
        FakeVideo(c, comment_count=0, transcript="no_captions"),  # comments only -> partial
        FakeVideo(d, comments="disabled", transcript="error"),  # neither -> metadata_only
    )
    run = s.collector.collect("iPhone 17 Pro", ["camera"])

    assert [v.data_quality for v in run.videos] == ["full", "partial", "partial", "metadata_only"]
    assert run.path == tmp_path / "runs" / "iphone-17-pro" / "2026-12-14T10-30-00Z.json"

    record = json.loads(run.path.read_text(encoding="utf-8"))
    assert record["schema"] == 1
    assert record["summary"]["product"] == "iPhone 17 Pro"
    assert record["summary"]["keywords"] == ["camera"]
    assert len(record["videos"]) == 4
    assert record["videos"][0]["comments"]["comments"][0]["text"] == "Nice phone"
    assert record["videos"][0]["transcript"]["transcript"]["text"] == "great"

    counts = run.summary.counts
    assert counts["videos"] == 4
    assert counts["comments"] == 1
    assert counts["quality_full"] == 1
    assert counts["quality_partial"] == 2
    assert counts["quality_metadata_only"] == 1
    assert counts["comments_disabled"] == 2
    assert counts["transcripts_no_captions"] == 1
    assert set(run.summary.stage_seconds) == {
        "cleanup", "search", "details", "comments", "transcripts"
    }
    # 5 queries (4 templates + 1 keyword), 1 details batch, 3 comment calls (one skipped)
    assert run.summary.quota == {"search_calls_used": 5, "units_used": 4}


def test_run_file_has_no_commenter_identity(tmp_path: Path) -> None:
    run = make(tmp_path, FakeVideo(ids(1)[0])).collector.collect("Phone")
    raw = run.path.read_text(encoding="utf-8")
    assert "Secret Person" not in raw
    assert "UC-secret" not in raw


# --- cache use and quota saving ---------------------------------------------


def test_second_run_reuses_cached_comments_and_transcripts(tmp_path: Path) -> None:
    s = make(tmp_path, *(FakeVideo(i) for i in ids(3)))
    s.collector.collect("Phone")
    s.world.requests.clear()
    s.world.transcript_calls.clear()
    units_before = s.quota.units_used

    s.clock.now = START + timedelta(hours=1)
    run = s.collector.collect("Phone")

    assert "commentThreads" not in s.world.requests
    assert s.world.transcript_calls == []
    assert "videos" in s.world.requests  # details are always fetched fresh
    assert s.quota.units_used - units_before == 1
    assert run.summary.counts["comments_from_cache"] == 3
    assert run.summary.counts["transcripts_from_cache"] == 3
    assert [v.data_quality for v in run.videos] == ["full"] * 3


def test_zero_comment_count_makes_no_request(tmp_path: Path) -> None:
    s = make(tmp_path, FakeVideo(ids(1)[0], comment_count=0))
    run = s.collector.collect("Phone")
    assert "commentThreads" not in s.world.requests
    assert run.videos[0].comments == CommentsResult(ids(1)[0], "ok")
    assert run.summary.counts["comments_skipped_zero"] == 1


def test_hidden_comment_count_still_asks_youtube(tmp_path: Path) -> None:
    s = make(tmp_path, FakeVideo(ids(1)[0], comment_count=None))
    s.collector.collect("Phone")
    assert "commentThreads" in s.world.requests


# --- transcripts: pauses and the 3-strikes rule ------------------------------


def test_pauses_between_transcript_requests_only(tmp_path: Path) -> None:
    s = make(tmp_path, *(FakeVideo(i) for i in ids(3)))
    s.collector.collect("Phone")
    assert s.pauses == [1.0, 1.0]  # between 3 requests, not before the first

    s.pauses.clear()
    s.collector.collect("Phone")  # all cached now
    assert s.pauses == []


def test_three_blocks_in_a_row_stop_transcript_requests(tmp_path: Path) -> None:
    s = make(tmp_path, *(FakeVideo(i, transcript="blocked") for i in ids(5)))
    run = s.collector.collect("Phone")
    assert s.world.transcript_calls == ids(5)[:3]
    assert [v.transcript.status for v in run.videos] == ["blocked"] * 5
    assert run.summary.counts["transcripts_not_tried"] == 2


def test_a_success_resets_the_block_count(tmp_path: Path) -> None:
    statuses: list[TranscriptStatus] = ["blocked", "blocked", "ok", "blocked", "blocked", "ok"]
    s = make(tmp_path, *(FakeVideo(i, transcript=t) for i, t in zip(ids(6), statuses, strict=True)))
    s.collector.collect("Phone")
    assert len(s.world.transcript_calls) == 6


def test_blocked_transcripts_are_retried_next_run(tmp_path: Path) -> None:
    s = make(tmp_path, FakeVideo(ids(1)[0], transcript="blocked"))
    s.collector.collect("Phone")
    s.collector.collect("Phone")
    assert len(s.world.transcript_calls) == 2


# --- failures ----------------------------------------------------------------


def test_one_failing_video_does_not_stop_the_run(tmp_path: Path) -> None:
    a, b = ids(2)
    s = make(tmp_path, FakeVideo(a, comments="500"), FakeVideo(b))
    run = s.collector.collect("Phone")
    assert [v.comments.status for v in run.videos] == ["error", "ok"]
    assert [v.data_quality for v in run.videos] == ["partial", "full"]


@pytest.mark.parametrize(
    "quota", [QuotaTracker(search_limit=3), QuotaTracker(unit_limit=50)], ids=["searches", "units"]
)
def test_refuses_to_start_without_worst_case_quota(tmp_path: Path, quota: QuotaTracker) -> None:
    s = make(tmp_path, FakeVideo(ids(1)[0]), quota=quota)
    with pytest.raises(QuotaExceededError):
        s.collector.collect("Phone")
    assert s.world.requests == []
    assert not (tmp_path / "runs").exists()


# --- 30-day clean-up of run files (NFR-07) ------------------------------------


def test_old_run_files_are_purged(tmp_path: Path) -> None:
    s = make(tmp_path, FakeVideo(ids(1)[0]))
    old = s.collector.collect("Phone").path
    folder = old.parent
    (folder / "broken.json").write_text("{nope", encoding="utf-8")
    (folder / "half.json.tmp").write_text("...", encoding="utf-8")

    s.clock.now = START + timedelta(days=31)
    new = s.collector.collect("Phone")

    assert not old.exists()
    assert sorted(p.name for p in folder.iterdir()) == [new.path.name]
    assert new.summary.counts["run_files_purged"] == 3


def test_recent_run_files_are_kept(tmp_path: Path) -> None:
    s = make(tmp_path, FakeVideo(ids(1)[0]))
    first = s.collector.collect("Phone").path
    s.clock.now = START + timedelta(days=5)
    s.collector.collect("Phone")
    assert first.exists()


def test_cached_parts_leave_a_newer_run_file_after_30_days(tmp_path: Path) -> None:
    a, b = ids(2)
    s = make(tmp_path, FakeVideo(a))
    s.collector.collect("Phone")
    s.world.videos.append(FakeVideo(b))
    s.clock.now = START + timedelta(days=20)
    second = s.collector.collect("Phone").path  # a from the cache, b fetched now
    before = json.loads(second.read_text(encoding="utf-8"))
    assert before["fetched_at"] == {
        "comments": {a: START.isoformat()}, "transcript": {a: START.isoformat()}}

    s.clock.now = START + timedelta(days=31)
    third = s.collector.collect("Phone")
    counts = third.summary.counts
    assert (counts["run_files_purged"], counts["run_file_parts_purged"]) == (1, 2)
    after = json.loads(second.read_text(encoding="utf-8"))
    old, new = after["videos"]
    assert old["comments"] == {"video_id": a, "status": "purged", "comments": []}
    assert old["transcript"] == {"video_id": a, "status": "purged", "transcript": None}
    assert old["details"] == before["videos"][0]["details"]  # fetched by the run itself
    assert new == before["videos"][1]

    s.clock.now += timedelta(days=1)
    assert s.collector.purge_old_runs() == (0, 0)  # nothing left to remove


def test_a_run_file_without_fetch_times_uses_the_cache(tmp_path: Path) -> None:
    a = ids(1)[0]
    s = make(tmp_path, FakeVideo(a))
    s.collector.collect("Phone")
    s.clock.now = START + timedelta(days=20)
    second = s.collector.collect("Phone").path
    record = json.loads(second.read_text(encoding="utf-8"))
    del record["fetched_at"]  # as written before this field existed
    second.write_text(json.dumps(record), encoding="utf-8")

    s.clock.now = START + timedelta(days=31)
    s.collector.collect("Phone")  # also empties the cache, but only afterwards
    (video,) = json.loads(second.read_text(encoding="utf-8"))["videos"]
    assert video["comments"]["status"] == video["transcript"]["status"] == "purged"


# --- saving to the database (ADR-0003) ------------------------------------------


def test_the_database_gets_the_same_record_as_the_run_file(tmp_path: Path) -> None:
    a, b = ids(2)
    s = make(tmp_path, FakeVideo(a), FakeVideo(b, comments="disabled", transcript="blocked"))
    run = s.collector.collect("Phone", ["camera"])
    ((record, _),) = s.store.saved
    assert record == json.loads(run.path.read_text(encoding="utf-8"))


def test_cached_parts_keep_their_real_fetch_time(tmp_path: Path) -> None:
    a, b = ids(2)
    s = make(tmp_path, FakeVideo(a), FakeVideo(b, comments="500", transcript="blocked"))
    s.collector.collect("Phone")
    s.clock.now = START + timedelta(days=3)
    s.collector.collect("Phone")

    first, second = (fetched for _, fetched in s.store.saved)
    assert first == {}  # all fetched by the run itself: the store uses the run's start
    # b's failures were not cached, so the second run asked again and lists only a's parts.
    assert second == {("comments", a): START, ("transcript", a): START}


def test_database_is_purged_before_any_request(tmp_path: Path) -> None:
    s = make(tmp_path, FakeVideo(ids(1)[0]))
    s.store.purged = {"comments": 4, "videos": 1}
    run = s.collector.collect("Phone")
    assert s.store.purge_calls == [(START, 0)]
    assert run.summary.counts["db_rows_purged"] == 5


def test_a_failed_save_keeps_the_run_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    s = make(tmp_path, FakeVideo(ids(1)[0]))
    s.store.fail_on = "save"
    with caplog.at_level(logging.INFO), pytest.raises(DatabaseError, match="database is down"):
        s.collector.collect("Phone")
    (path,) = (tmp_path / "runs" / "phone").iterdir()
    assert len(json.loads(path.read_text(encoding="utf-8"))["videos"]) == 1
    assert "launch_radar.quota" in {r.name for r in caplog.records}  # usage is still logged


def test_a_dead_database_stops_the_run_for_free(tmp_path: Path) -> None:
    s = make(tmp_path, FakeVideo(ids(1)[0]))
    s.store.fail_on = "purge"
    with pytest.raises(DatabaseError):
        s.collector.collect("Phone")
    assert s.world.requests == s.world.transcript_calls == []
    assert (s.quota.search_calls_used, s.quota.units_used) == (0, 0)
    assert not (tmp_path / "runs").exists()


def test_every_run_is_written_down_first_with_the_most_it_may_use(tmp_path: Path) -> None:
    setup = make(tmp_path, FakeVideo(ids(1)[0]))
    setup.collector.collect("Phone X", ["camera"])
    assert setup.store.history == [("running", "Phone X", 5, 51)]  # a good run is saved later


def test_a_failed_run_is_written_down_with_what_it_used(tmp_path: Path) -> None:
    setup = make(tmp_path, FakeVideo(ids(1)[0]), quota=QuotaTracker(search_limit=3))
    with pytest.raises(QuotaExceededError):
        setup.collector.collect("Phone X")
    assert setup.store.history[-1] == (
        "failed", "not enough quota: Need 4 search calls but only 3 of 3 remain today", 0, 0)

    setup = make(tmp_path / "b", FakeVideo(ids(1)[0]))
    setup.store.fail_on = "save"
    with pytest.raises(DatabaseError):
        setup.collector.collect("Phone X")
    status, reason, searches, units = setup.store.history[-1]
    assert (status, reason) == ("failed", "the database refused the save or was lost")
    assert (searches, units) == (setup.quota.search_calls_used, setup.quota.units_used) != (0, 0)


def test_a_run_that_cannot_be_written_down_does_not_start(tmp_path: Path) -> None:
    setup = make(tmp_path, FakeVideo(ids(1)[0]))
    setup.store.fail_on = "everything"
    with pytest.raises(DatabaseError):
        setup.collector.collect("Phone X")
    assert setup.store.world.requests == []


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (httpx.HTTPStatusError("x", request=httpx.Request("GET", "https://y/?key=SECRET"),
                               response=httpx.Response(403, json={
                                   "error": {"errors": [{"reason": "quotaExceeded"}]}})),
         "YouTube refused the request (HTTP 403: quotaExceeded)"),
        (httpx.ConnectTimeout("https://y/?key=SECRET"), "could not reach YouTube (ConnectTimeout)"),
        (KeyboardInterrupt(), "stopped by hand"),
        (RuntimeError("SECRET"), "unexpected error (RuntimeError)"),
    ],
)
def test_failure_reasons_are_short_and_hold_no_address(error: BaseException, reason: str) -> None:
    assert failure_reason(error) == reason


def test_collected_runs_come_back_from_the_real_database(tmp_path: Path, built_db: Engine) -> None:
    store = Store(built_db)
    c, a, b = reversed(ids(3))  # search order is not ID order
    s = make(
        tmp_path, FakeVideo(c), FakeVideo(a, comments="disabled"),
        FakeVideo(b, transcript="no_captions"), store=store,
    )
    s.collector.collect("Phone", ["camera"])
    s.clock.now = START + timedelta(days=3)
    run = s.collector.collect("Phone", ["camera"])  # comments and transcripts from the cache

    back = store.load_run("Phone")
    assert back is not None
    record = json.loads(run.path.read_text(encoding="utf-8"))
    assert [v["details"]["video_id"] for v in back["videos"]] == [c, a, b]
    assert back["videos"] == record["videos"]
    assert back["summary"] == record["summary"]
    with built_db.connect() as connection:
        times = [*connection.scalars(select(CommentRow.fetched_at)),
                 *connection.scalars(select(TranscriptRow.fetched_at))]
    assert times == [START] * 4  # 2 comments, 2 transcripts: not the second run's time


# --- monitoring runs (FR-06) --------------------------------------------------------

WINDOW = Window.from_launch(START.date() - timedelta(days=10))


def searches_after(world: World) -> set[str]:
    return {p["publishedAfter"] for p in world.params if "q" in p}


def comment_requests(world: World) -> dict[str, str]:
    """Video ID -> order of every comment request."""
    return {p["videoId"]: p["order"] for p in world.params if "videoId" in p}


def test_a_monitoring_run_fetches_only_what_is_new(tmp_path: Path, built_db: Engine) -> None:
    store = Store(built_db)
    store.watch_product("Phone", WINDOW)
    quiet, busy, unlucky, late = (FakeVideo(i) for i in ids(4))
    unlucky.comments, unlucky.transcript = "500", "blocked"
    s = make(tmp_path, quiet, busy, unlucky, store=store)

    first = s.collector.collect("Phone", [], WINDOW)
    early = WINDOW.videos_from().astimezone(UTC)
    assert searches_after(s.world) == {early.strftime("%Y-%m-%dT%H:%M:%SZ")}
    assert set(comment_requests(s.world).values()) == {"relevance"}
    assert first.summary.counts["videos_new"] == 3

    s.world.params.clear()
    s.world.transcript_calls.clear()
    s.world.videos.append(late)
    busy.comment_count, unlucky.comments, unlucky.transcript = 9, "ok", "ok"
    s.clock.now = START + timedelta(days=3)
    second = s.collector.collect("Phone", [], WINDOW)

    assert searches_after(s.world) == {"2026-12-12T10:30:00Z"}  # 2 days of overlap
    assert comment_requests(s.world) == {
        late.video_id: "relevance", busy.video_id: "time", unlucky.video_id: "relevance"}
    assert s.world.transcript_calls == [late.video_id, unlucky.video_id]  # new ones first
    counts = second.summary.counts
    assert (counts["videos_new"], counts["videos_refreshed"], counts["videos_tried_again"]) == (
        1, 1, 1)
    assert [v.details.video_id for v in second.videos] == [
        late.video_id, busy.video_id, unlucky.video_id]

    # The analysis still sees every video of the launch, this run's first.
    back = store.load_run("Phone")
    assert back is not None
    assert [v["details"]["video_id"] for v in back["videos"]] == [
        late.video_id, busy.video_id, unlucky.video_id, quiet.video_id]
    assert {v["data_quality"] for v in back["videos"]} == {"full"}

    s.world.params.clear()
    s.clock.now = START + timedelta(days=4)
    third = s.collector.collect("Phone", [], WINDOW)  # nothing happened since
    assert third.videos == [] and comment_requests(s.world) == {}


def test_a_failed_run_does_not_move_the_search_start(tmp_path: Path, built_db: Engine) -> None:
    store = Store(built_db)
    s = make(tmp_path, FakeVideo(ids(1)[0]), store=store)
    s.collector.collect("Phone")  # a one-time look before `watch` is not a monitoring run
    store.watch_product("Phone", WINDOW)
    later = START + timedelta(days=1)
    store.start_run("Phone", later, search_calls=4, units=51)
    store.fail_run("Phone", later, later, "no connection", search_calls=0, units=0)
    progress = store.load_progress("Phone", WINDOW.videos_from())
    assert progress.last_run is None
    assert list(progress.videos) == ids(1)
    assert store.load_progress("Phone", START).videos == {}  # published before that


def test_most_active_are_the_15_that_gained_the_most() -> None:
    known = {v: KnownVideo(10, False, False) for v in ids(20)}
    details = [VideoDetails(v, "", "", "", "", 0, 0, 0, 10 + n) for n, v in enumerate(ids(20))]
    assert most_active(details, known) == list(reversed(ids(20)))[:15]
    still = [VideoDetails(ids(20)[3], "", "", "", "", 0, 0, 0, None)]
    assert most_active(still, known) == []


def test_the_planned_quota_covers_known_videos_too() -> None:
    assert Plan(4).units == 51
    known = {v: KnownVideo(0, n < 2, False) for n, v in enumerate(ids(60))}
    assert Plan(4, True, START, known).units == 3 + 50 + 15 + 2


# --- small helpers -------------------------------------------------------------


@pytest.mark.parametrize(
    ("comments", "transcript", "expected"),
    [
        ("ok", "ok", "full"),
        ("ok", "no_captions", "partial"),
        ("disabled", "ok", "partial"),
        ("error", "blocked", "metadata_only"),
    ],
)
def test_grade(comments: CommentsStatus, transcript: TranscriptStatus, expected: str) -> None:
    assert grade(CommentsResult("v", comments), TranscriptResult("v", transcript)) == expected


@pytest.mark.parametrize(
    ("name", "slug"),
    [("iPhone 17 Pro", "iphone-17-pro"), ("  Car X!! ", "car-x"), ("आईफोन", "product")],
)
def test_slugify(name: str, slug: str) -> None:
    assert slugify(name) == slug
