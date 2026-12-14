"""Collect a full dataset for one product and write it as a run file (M1).

Steps: clean up old data, check quota, search, details, comments, transcripts, grade
each video, then write `data/runs/<product>/<timestamp>.json`. One failing video never
stops the run (FR-07, NFR-04): it gets a status and a lower data_quality grade.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from launch_radar.cache import RETENTION_DAYS, JsonCache
from launch_radar.search import MAX_VIDEOS, build_queries, collect_videos
from launch_radar.transcripts import TranscriptProvider, TranscriptResult
from launch_radar.youtube import MAX_RESULTS_PER_PAGE, CommentsResult, VideoDetails, YouTubeClient

logger = logging.getLogger(__name__)

RUN_SCHEMA_VERSION = 1
DEFAULT_RUNS_DIR = Path("data/runs")
TRANSCRIPT_PAUSE_S = 1.0  # between real transcript requests, to look less like a bot (R1)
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


def grade(comments: CommentsResult, transcript: TranscriptResult) -> DataQuality:
    """full = comments and transcript, partial = one of them, metadata_only = neither."""
    have_comments = comments.status == "ok"
    have_transcript = transcript.status == "ok"
    if have_comments and have_transcript:
        return "full"
    if have_comments or have_transcript:
        return "partial"
    return "metadata_only"


def slugify(text: str) -> str:
    """Turn a product name into a folder name: "iPhone 17 Pro" becomes "iphone-17-pro"."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "product"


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
    ) -> None:
        self._client = client
        self._transcripts = transcripts
        self._cache = cache
        self._runs_dir = Path(runs_dir)
        self._clock = clock
        self._sleep = sleep
        self._timer = timer
        self._pause_s = pause_s

    def collect(self, product_name: str, keywords: Iterable[str] = ()) -> RunResult:
        keywords = list(keywords)
        started_at = self._clock()
        stage_seconds: dict[str, float] = {}
        counts: Counter[str] = Counter()

        def stage(name: str, began: float) -> None:
            stage_seconds[name] = round(self._timer() - began, 3)

        began = self._timer()
        self._cache.purge_older_than(RETENTION_DAYS)
        counts["run_files_purged"] = self.purge_old_runs(RETENTION_DAYS)
        stage("cleanup", began)

        # NFR-03: refuse to start unless the worst case fits (all searches, details, comments).
        queries = build_queries(product_name, keywords)
        detail_batches = -(-MAX_VIDEOS // MAX_RESULTS_PER_PAGE)
        self._client.quota.ensure_can_afford(
            search_calls=len(queries), units=detail_batches + MAX_VIDEOS
        )

        began = self._timer()
        hits = collect_videos(self._client, product_name, keywords)
        stage("search", began)

        began = self._timer()
        details = self._client.get_video_details([hit.video_id for hit in hits])
        for item in details:
            self._cache.save_video_details(item)
        counts["videos_found"] = len(hits)
        counts["videos_without_details"] = len(hits) - len(details)
        stage("details", began)

        began = self._timer()
        comments = {item.video_id: self._comments_for(item, counts) for item in details}
        stage("comments", began)

        began = self._timer()
        transcripts = self._transcripts_for([item.video_id for item in details], counts)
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
        path = self._write_run(product_name, started_at, summary, videos)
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
        return RunResult(summary, videos, path)

    # --- steps -------------------------------------------------------------

    def _comments_for(self, details: VideoDetails, counts: Counter[str]) -> CommentsResult:
        cached = self._cache.load_comments(details.video_id)
        if cached is not None:
            counts["comments_from_cache"] += 1
            return cached.value
        if details.comment_count == 0:
            # Nothing to fetch. Not cached, so new comments are picked up next run.
            counts["comments_skipped_zero"] += 1
            return CommentsResult(details.video_id, "ok")
        result = self._client.get_comments(details.video_id)
        self._cache.save_comments(result)
        return result

    def _transcripts_for(
        self, video_ids: list[str], counts: Counter[str]
    ) -> dict[str, TranscriptResult]:
        results: dict[str, TranscriptResult] = {}
        blocks_in_a_row = 0
        requested = False
        for video_id in video_ids:
            cached = self._cache.load_transcript(video_id)
            if cached is not None:
                counts["transcripts_from_cache"] += 1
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

    def _write_run(
        self,
        product_name: str,
        started_at: datetime,
        summary: RunSummary,
        videos: list[VideoRecord],
    ) -> Path:
        folder = self._runs_dir / slugify(product_name)
        folder.mkdir(parents=True, exist_ok=True)
        stamp = started_at.astimezone(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
        path = folder / f"{stamp}.json"
        record: dict[str, Any] = {
            "schema": RUN_SCHEMA_VERSION,
            "summary": asdict(summary),
            "videos": [asdict(video) for video in videos],
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return path

    def purge_old_runs(self, days: int = RETENTION_DAYS) -> int:
        """Delete run files started more than `days` ago (NFR-07). Returns how many."""
        if not self._runs_dir.is_dir():
            return 0
        cutoff = self._clock() - timedelta(days=days)
        deleted = 0
        for path in self._runs_dir.glob("*/*.json*"):
            try:
                if path.suffix == ".tmp":
                    raise ValueError("leftover from an interrupted write")
                record = json.loads(path.read_text(encoding="utf-8"))
                expired = datetime.fromisoformat(record["summary"]["started_at"]) < cutoff
            except (OSError, ValueError, KeyError, TypeError):
                expired = True  # unusable, and may still hold YouTube data
            if expired:
                path.unlink()
                deleted += 1
        return deleted
