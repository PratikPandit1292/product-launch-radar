"""Collect a full dataset for one product, write it as a run file (M1) and save it to
PostgreSQL (ADR-0003, M4).

Steps: clean up old data, check quota, search, details, comments, transcripts, grade
each video, write `data/runs/<product>/<timestamp>.json`, then save the same record to the
database. One failing video never stops the run (FR-07, NFR-04): it gets a status and a
lower data_quality grade.

For a watched product (FR-06), the first run searches from 7 days before the launch. Later
runs search only for videos published since the last good run, fetch the newest comments of the
15 known videos that gained the most, and try failed comments and transcripts again.

The clean-up uses the database before any quota is spent, so a run stops for free when the
database is down. The run file is written first, so if only the database save fails, what was
collected is kept and `launch-radar db import` can copy it in later.

Every run is in the run history, failed ones too. It is written down at the start with the
most quota it may use, and corrected at the end, so a run that is killed halfway can never make
the daily count (NFR-03) too low.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from launch_radar.cache import RETENTION_DAYS, JsonCache, fetch_times
from launch_radar.db import DatabaseError
from launch_radar.db.store import FetchTimes, KnownVideo, Progress
from launch_radar.naming import slugify as slugify  # re-exported for the other steps
from launch_radar.quota import QuotaExceededError
from launch_radar.search import MAX_VIDEOS, build_queries, collect_videos
from launch_radar.transcripts import TranscriptProvider, TranscriptResult
from launch_radar.window import Window
from launch_radar.youtube import (
    MAX_RESULTS_PER_PAGE,
    CommentsResult,
    VideoDetails,
    YouTubeClient,
    error_reason,
)

logger = logging.getLogger(__name__)

RUN_SCHEMA_VERSION = 1
PURGED = "purged"  # the status of a part removed from a run file by the 30-day deletion
DEFAULT_RUNS_DIR = Path("data/runs")
TRANSCRIPT_PAUSE_S = 1.0  # between real transcript requests, to look less like a bot (R1)
MAX_REFRESHED = 15  # known videos whose comments are fetched again in a run (FR-06, D12)
# Search again over the last days: YouTube lists some videos late. Known ones are left out.
SEARCH_OVERLAP = timedelta(days=2)
MAX_CONSECUTIVE_BLOCKS = 3  # stop asking for transcripts after this many blocks in a row

DataQuality = Literal["full", "partial", "metadata_only"]


@dataclass(frozen=True)
class VideoRecord:
    """Everything collected for one video, plus how complete it is (FR-07)."""

    details: VideoDetails
    comments: CommentsResult
    transcript: TranscriptResult
    data_quality: DataQuality


@dataclass(frozen=True)
class RunSummary:
    """What a run did, for logs and the run file (NFR-09)."""

    product: str
    keywords: list[str]
    started_at: str
    finished_at: str
    stage_seconds: dict[str, float]
    counts: dict[str, int]
    quota: dict[str, int]


@dataclass(frozen=True)
class RunResult:
    summary: RunSummary
    videos: list[VideoRecord]
    path: Path


class RunStore(Protocol):
    """What the collector needs from the database store, so tests can pass a fake one."""

    def start_run(
        self, product: str, started_at: datetime, *, search_calls: int, units: int
    ) -> None: ...

    def fail_run(
        self, product: str, started_at: datetime, finished_at: datetime, reason: str, *,
        search_calls: int, units: int,
    ) -> None: ...

    def load_progress(self, product: str, videos_from: datetime) -> Progress: ...

    def save_run(self, record: dict[str, Any], fetched: FetchTimes) -> None: ...

    def purge(self, now: datetime) -> dict[str, int]: ...


def grade(comments: CommentsResult, transcript: TranscriptResult) -> DataQuality:
    """full = comments and transcript, partial = one of them, metadata_only = neither."""
    have_comments = comments.status == "ok"
    have_transcript = transcript.status == "ok"
    if have_comments and have_transcript:
        return "full"
    if have_comments or have_transcript:
        return "partial"
    return "metadata_only"


@dataclass(frozen=True)
class Plan:
    """What a run will look for, and the most quota that can take (NFR-03)."""

    queries: int
    monitoring: bool = False
    published_after: datetime | None = None
    known: dict[str, KnownVideo] = field(default_factory=dict)

    @property
    def units(self) -> int:
        """Details of new and known videos, then one comment request per video that gets one."""
        details = -(-(MAX_VIDEOS + len(self.known)) // MAX_RESULTS_PER_PAGE)
        failed = sum(v.comments_failed for v in self.known.values())
        return details + MAX_VIDEOS + min(len(self.known), MAX_REFRESHED + failed)


def most_active(details: Iterable[VideoDetails], known: dict[str, KnownVideo]) -> list[str]:
    """The known videos that gained the most comments since they were last saved, at most 15."""
    gained = {d.video_id: (d.comment_count or 0) - known[d.video_id].comment_count
              for d in details if d.video_id in known}
    ranked = sorted((v for v, n in gained.items() if n > 0), key=lambda v: (-gained[v], v))
    return ranked[:MAX_REFRESHED]


def failure_reason(exc: BaseException) -> str:
    """One line for the run history. Never an address or a key."""
    if isinstance(exc, httpx.HTTPStatusError):
        detail = error_reason(exc.response) or exc.response.reason_phrase
        return f"YouTube refused the request (HTTP {exc.response.status_code}: {detail})"
    if isinstance(exc, httpx.TransportError):
        return f"could not reach YouTube ({type(exc).__name__})"
    if isinstance(exc, QuotaExceededError):
        return f"not enough quota: {exc}"
    if isinstance(exc, DatabaseError):
        return "the database refused the save or was lost"
    if isinstance(exc, KeyboardInterrupt):
        return "stopped by hand"
    return f"unexpected error ({type(exc).__name__})"


class Collector:
    """Runs every collection step for one product. All outside services are passed in."""

    def __init__(
        self,
        client: YouTubeClient,
        transcripts: TranscriptProvider,
        cache: JsonCache,
        runs_dir: Path = DEFAULT_RUNS_DIR,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], None] = time.sleep,
        timer: Callable[[], float] = time.perf_counter,
        pause_s: float = TRANSCRIPT_PAUSE_S,
        *,
        store: RunStore,
    ) -> None:
        self._client = client
        self._transcripts = transcripts
        self._cache = cache
        self._runs_dir = Path(runs_dir)
        self._clock = clock
        self._sleep = sleep
        self._timer = timer
        self._pause_s = pause_s
        self._store = store

    def collect(
        self, product_name: str, keywords: Iterable[str] = (), window: Window | None = None
    ) -> RunResult:
        """One run; with a window, a monitoring run (FR-06). Raises what stopped it, after
        writing that down in the run history."""
        keywords = list(keywords)
        started_at = self._clock()
        plan = self._plan(product_name, len(build_queries(product_name, keywords)), window)
        self._store.start_run(
            product_name, started_at, search_calls=plan.queries, units=plan.units)
        try:
            return self._run(product_name, keywords, started_at, plan)
        except BaseException as exc:
            self._save_failure(product_name, started_at, exc)
            raise

    def _plan(self, product: str, queries: int, window: Window | None) -> Plan:
        if window is None:
            return Plan(queries)
        videos_from = window.videos_from()
        progress = self._store.load_progress(product, videos_from)
        after = videos_from
        if progress.last_run is not None:
            after = max(after, progress.last_run - SEARCH_OVERLAP)
        return Plan(queries, True, after, progress.videos)

    def _save_failure(self, product: str, started_at: datetime, exc: BaseException) -> None:
        quota = self._client.quota
        try:
            self._store.fail_run(product, started_at, self._clock(), failure_reason(exc),
                                 search_calls=quota.search_calls_used, units=quota.units_used)
        except DatabaseError as lost:  # the first error is the one to report
            logger.warning("The failed run could not be written down: %s", lost)

    def _run(
        self, product_name: str, keywords: list[str], started_at: datetime, plan: Plan,
    ) -> RunResult:
        stage_seconds: dict[str, float] = {}
        counts: Counter[str] = Counter()
        # When parts from the cache were really fetched, for the 30-day deletion (NFR-07).
        # Parts fetched by this run are left out: the store uses the run's start for them.
        fetched: dict[tuple[str, str], datetime] = {}

        def stage(name: str, began: float) -> None:
            stage_seconds[name] = round(self._timer() - began, 3)

        began = self._timer()
        # Run files first: for older ones, only the cache knows when a part was fetched.
        purged = self.purge_old_runs(RETENTION_DAYS)
        counts["run_files_purged"], counts["run_file_parts_purged"] = purged
        self._cache.purge_older_than(RETENTION_DAYS)
        counts["db_rows_purged"] = sum(self._store.purge(self._clock()).values())
        stage("cleanup", began)

        # NFR-03: refuse to start unless the worst case fits (all searches, details, comments).
        self._client.quota.ensure_can_afford(search_calls=plan.queries, units=plan.units)

        began = self._timer()
        hits = collect_videos(
            self._client, product_name, keywords,
            published_after=plan.published_after, known=plan.known.keys())
        stage("search", began)

        began = self._timer()
        found = self._client.get_video_details([*(hit.video_id for hit in hits), *plan.known])
        refresh = set(most_active(found, plan.known))
        again = {v for v, k in plan.known.items() if k.comments_failed or k.transcript_failed}
        # New videos first, so they get their transcripts before any block (R1).
        details = [d for d in found if d.video_id not in plan.known]
        new = len(details)
        details += [d for d in found if d.video_id in refresh | again]
        if plan.monitoring:
            counts["monitoring_run"] = 1
            counts["videos_new"] = new
            counts["videos_refreshed"] = len(refresh)
            counts["videos_tried_again"] = len(details) - new - len(refresh)
        for item in details:
            self._cache.save_video_details(item)
        counts["videos_found"] = len(hits)
        counts["videos_without_details"] = len(hits) - new
        stage("details", began)

        began = self._timer()
        comments = {
            item.video_id: self._comments_for(item, counts, fetched, item.video_id in refresh)
            for item in details
        }
        stage("comments", began)

        began = self._timer()
        transcripts = self._transcripts_for([item.video_id for item in details], counts, fetched)
        stage("transcripts", began)

        videos = [
            VideoRecord(
                item,
                comments[item.video_id],
                transcripts[item.video_id],
                grade(comments[item.video_id], transcripts[item.video_id]),
            )
            for item in details
        ]
        counts["videos"] = len(videos)
        counts["comments"] = sum(len(v.comments.comments) for v in videos)
        for video in videos:
            counts[f"comments_{video.comments.status}"] += 1
            counts[f"transcripts_{video.transcript.status}"] += 1
            counts[f"quality_{video.data_quality}"] += 1

        quota = self._client.quota
        summary = RunSummary(
            product=product_name,
            keywords=keywords,
            started_at=started_at.isoformat(),
            finished_at=self._clock().isoformat(),
            stage_seconds=stage_seconds,
            counts=dict(sorted(counts.items())),
            quota={"search_calls_used": quota.search_calls_used, "units_used": quota.units_used},
        )
        record: dict[str, Any] = {
            "schema": RUN_SCHEMA_VERSION,
            "summary": asdict(summary),
            "fetched_at": {
                kind: {video_id: time.isoformat()
                       for (k, video_id), time in fetched.items() if k == kind}
                for kind in ("comments", "transcript")
            },
            "videos": [asdict(video) for video in videos],
        }
        path = self._write_run(product_name, started_at, record)
        logger.info(
            "Run for %r: %d videos (%d full, %d partial, %d metadata only) -> %s",
            product_name,
            len(videos),
            counts["quality_full"],
            counts["quality_partial"],
            counts["quality_metadata_only"],
            path,
        )
        quota.log_summary()
        # Last, so a failure here loses neither the run file nor the log lines above.
        self._store.save_run(record, fetched)
        return RunResult(summary, videos, path)

    # --- steps -------------------------------------------------------------

    def _comments_for(
        self,
        details: VideoDetails,
        counts: Counter[str],
        fetched: dict[tuple[str, str], datetime],
        refresh: bool = False,
    ) -> CommentsResult:
        cached = None if refresh else self._cache.load_comments(details.video_id)
        if cached is not None:
            counts["comments_from_cache"] += 1
            fetched["comments", details.video_id] = cached.fetched_at
            return cached.value
        if details.comment_count == 0:
            # Nothing to fetch. Not cached, so new comments are picked up next run.
            counts["comments_skipped_zero"] += 1
            return CommentsResult(details.video_id, "ok")
        # The top comments are saved already, so a refresh asks for the newest ones.
        result = self._client.get_comments(details.video_id, newest_first=refresh)
        self._cache.save_comments(result)
        return result

    def _transcripts_for(
        self,
        video_ids: list[str],
        counts: Counter[str],
        fetched: dict[tuple[str, str], datetime],
    ) -> dict[str, TranscriptResult]:
        results: dict[str, TranscriptResult] = {}
        blocks_in_a_row = 0
        requested = False
        for video_id in video_ids:
            cached = self._cache.load_transcript(video_id)
            if cached is not None:
                counts["transcripts_from_cache"] += 1
                fetched["transcript", video_id] = cached.fetched_at
                results[video_id] = cached.value
                continue
            if blocks_in_a_row >= MAX_CONSECUTIVE_BLOCKS:
                counts["transcripts_not_tried"] += 1
                results[video_id] = TranscriptResult(video_id, "blocked")
                continue
            if requested:
                self._sleep(self._pause_s)
            requested = True
            result = self._transcripts.fetch(video_id)
            self._cache.save_transcript(result)
            results[video_id] = result
            blocks_in_a_row = blocks_in_a_row + 1 if result.status == "blocked" else 0
            if blocks_in_a_row == MAX_CONSECUTIVE_BLOCKS:
                logger.warning(
                    "Transcripts blocked %d times in a row; skipping the rest this run",
                    MAX_CONSECUTIVE_BLOCKS,
                )
        return results

    # --- run files ---------------------------------------------------------

    def _write_run(self, product_name: str, started_at: datetime, record: dict[str, Any]) -> Path:
        folder = self._runs_dir / slugify(product_name)
        folder.mkdir(parents=True, exist_ok=True)
        stamp = started_at.astimezone(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
        path = folder / f"{stamp}.json"
        _write_json(path, record)
        return path

    def purge_old_runs(self, days: int = RETENTION_DAYS) -> tuple[int, int]:
        return purge_old_runs(self._runs_dir, self._cache, self._clock(), days)


def purge_old_runs(
    runs_dir: Path, cache: JsonCache, now: datetime, days: int = RETENTION_DAYS
) -> tuple[int, int]:
    """Delete run files started more than `days` ago, and from newer files the comments
    and transcripts that came from the cache and were fetched that long ago (NFR-07).
    Returns how many files, and how many of those parts."""
    if not runs_dir.is_dir():
        return 0, 0
    cutoff = now - timedelta(days=days)
    deleted = parts = 0
    for path in runs_dir.glob("*/*.json*"):
        try:
            if path.suffix == ".tmp":
                raise ValueError("leftover from an interrupted write")
            record = json.loads(path.read_text(encoding="utf-8"))
            expired = datetime.fromisoformat(record["summary"]["started_at"]) < cutoff
            removed = 0 if expired else _remove_old_parts(record, cache, cutoff)
        except (OSError, ValueError, KeyError, TypeError):
            expired = True  # unusable, and may still hold YouTube data
        if expired:
            path.unlink()
            deleted += 1
        elif removed:
            _write_json(path, record)
            parts += removed
    return deleted, parts


def _remove_old_parts(record: dict[str, Any], cache: JsonCache, cutoff: datetime) -> int:
    """Empty every part fetched before `cutoff` and mark it "purged". Returns how many."""
    old = {key for key, time in fetch_times(record, cache).items() if time < cutoff}
    empties: tuple[tuple[str, dict[str, Any]], ...] = (
        ("comments", {"comments": []}), ("transcript", {"transcript": None}))
    removed = 0
    for video in record["videos"]:
        video_id = str(video["details"]["video_id"])
        for kind, empty in empties:
            if (kind, video_id) in old and video[kind]["status"] != PURGED:
                video[kind] = {"video_id": video_id, "status": PURGED, **empty}
                removed += 1
    return removed


def _write_json(path: Path, record: dict[str, Any]) -> None:
    """Write the whole file or nothing: a crash never leaves half a file."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
