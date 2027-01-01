"""JSON file cache for collected YouTube data (ADR-0003, NFR-07).

One file per video and kind of data:

    <root>/videos/<video_id>.json       VideoDetails
    <root>/comments/<video_id>.json     CommentsResult
    <root>/transcripts/<video_id>.json  TranscriptResult

Callers use only the save_*/load_*/purge_older_than methods, so a PostgreSQL store with
the same methods can replace this class at M4 without changing them. We store our own
dataclasses, never raw API responses, because raw comment responses contain commenter
names and IDs (D5).
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Generic, TypeVar, cast, get_args

from launch_radar.transcripts import Transcript, TranscriptResult, TranscriptStatus
from launch_radar.youtube import Comment, CommentsResult, CommentsStatus, VideoDetails

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_CACHE_DIR = Path("data/cache")
RETENTION_DAYS = 30  # NFR-07: stored YouTube data is deleted within 30 days of fetching
# For the daily clean-up: the next one is a day away, so what turns 30 days old before then
# must go now.
DAILY_DAYS = RETENTION_DAYS - 1

# Real answers are kept. "blocked" and "error" are temporary, so the next run retries them.
CACHEABLE_COMMENT_STATUSES: frozenset[CommentsStatus] = frozenset({"ok", "disabled", "not_found"})
CACHEABLE_TRANSCRIPT_STATUSES: frozenset[TranscriptStatus] = frozenset({"ok", "no_captions"})

_KINDS = ("videos", "comments", "transcripts")
_VIDEO_ID_RE = re.compile(r"[A-Za-z0-9_-]{11}")

T = TypeVar("T")


@dataclass(frozen=True)
class Cached(Generic[T]):
    """A cached value and when it was fetched from YouTube."""

    value: T
    fetched_at: datetime


def _check_video_id(video_id: str) -> str:
    """YouTube IDs are 11 safe characters; anything else could escape the cache folder."""
    if not _VIDEO_ID_RE.fullmatch(video_id):
        raise ValueError(f"Invalid YouTube video ID: {video_id!r}")
    return video_id


def _status(value: Any, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise ValueError(f"Unknown status: {value!r}")
    return str(value)


def _decode_video(data: dict[str, Any]) -> VideoDetails:
    return VideoDetails(**data)


def _decode_comments(data: dict[str, Any]) -> CommentsResult:
    status = cast(CommentsStatus, _status(data["status"], get_args(CommentsStatus)))
    comments = [Comment(**c) for c in data["comments"]]
    return CommentsResult(data["video_id"], status, comments)


def _decode_transcript(data: dict[str, Any]) -> TranscriptResult:
    status = cast(TranscriptStatus, _status(data["status"], get_args(TranscriptStatus)))
    raw = data["transcript"]
    transcript = Transcript(**raw) if raw is not None else None
    return TranscriptResult(data["video_id"], status, transcript)


class JsonCache:
    """Saves and loads collected data as one JSON file per video and kind."""

    def __init__(
        self,
        root: Path = DEFAULT_CACHE_DIR,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._root = Path(root)
        self._clock = clock

    # --- video details -----------------------------------------------------

    def save_video_details(self, details: VideoDetails) -> None:
        self._write("videos", details.video_id, asdict(details))

    def load_video_details(self, video_id: str) -> Cached[VideoDetails] | None:
        return self._read("videos", video_id, _decode_video)

    # --- comments ----------------------------------------------------------

    def save_comments(self, result: CommentsResult) -> bool:
        """Save unless the status is temporary. Returns whether it was saved."""
        if result.status not in CACHEABLE_COMMENT_STATUSES:
            return False
        self._write("comments", result.video_id, asdict(result))
        return True

    def load_comments(self, video_id: str) -> Cached[CommentsResult] | None:
        return self._read("comments", video_id, _decode_comments)

    # --- transcripts -------------------------------------------------------

    def save_transcript(self, result: TranscriptResult) -> bool:
        """Save unless the status is temporary. Returns whether it was saved."""
        if result.status not in CACHEABLE_TRANSCRIPT_STATUSES:
            return False
        self._write("transcripts", result.video_id, asdict(result))
        return True

    def load_transcript(self, video_id: str) -> Cached[TranscriptResult] | None:
        return self._read("transcripts", video_id, _decode_transcript)

    # --- clean-up ----------------------------------------------------------

    def purge_older_than(self, days: int = RETENTION_DAYS) -> int:
        """Delete files fetched more than `days` ago (NFR-07). Returns how many were deleted.

        Unreadable files and leftovers from interrupted writes are deleted too: they cannot
        be used, and they may still hold YouTube data.
        """
        if days < 0:
            raise ValueError("days cannot be negative")
        cutoff = self._clock() - timedelta(days=days)
        deleted = 0
        for kind in _KINDS:
            folder = self._root / kind
            if not folder.is_dir():
                continue
            for leftover in folder.glob("*.tmp"):
                leftover.unlink()
                deleted += 1
            for path in folder.glob("*.json"):
                try:
                    fetched_at = datetime.fromisoformat(self._load_json(path)["fetched_at"])
                    expired = fetched_at < cutoff
                except (OSError, ValueError, KeyError, TypeError):
                    logger.warning("Deleting unreadable cache file %s", path)
                    expired = True
                if expired:
                    path.unlink()
                    deleted += 1
        if deleted:
            logger.info("Cache purge: deleted %d file(s) older than %d days", deleted, days)
        return deleted

    # --- file handling -----------------------------------------------------

    def _path(self, kind: str, video_id: str) -> Path:
        return self._root / kind / f"{_check_video_id(video_id)}.json"

    def _write(self, kind: str, video_id: str, data: dict[str, Any]) -> None:
        path = self._path(kind, video_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "schema": SCHEMA_VERSION,
            "fetched_at": self._clock().isoformat(),
            "data": data,
        }
        # Write a temporary file, then swap it in: a crash never leaves half a file.
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("cache file is not a JSON object")
        return record

    def _read(
        self, kind: str, video_id: str, decode: Callable[[dict[str, Any]], T]
    ) -> Cached[T] | None:
        path = self._path(kind, video_id)
        if not path.is_file():
            return None
        try:
            record = self._load_json(path)
            if record.get("schema") != SCHEMA_VERSION:
                logger.info("Ignoring %s: old cache format", path)
                return None
            fetched_at = datetime.fromisoformat(record["fetched_at"])
            return Cached(decode(record["data"]), fetched_at)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ignoring unreadable cache file %s (%r)", path, exc)
            return None


def fetch_times(run: dict[str, Any], cache: JsonCache) -> dict[tuple[str, str], datetime]:
    """When the "comments" and "transcript" of each video in a run file were really fetched,
    by (kind, video ID). Parts that are not listed were fetched by the run itself.

    A run file says so itself in `fetched_at`; for files from before that field, the cache
    knows. Never later than the run's start, so nothing is kept longer than it may be.
    """
    started = datetime.fromisoformat(run["summary"]["started_at"])
    recorded = run.get("fetched_at")
    times: dict[tuple[str, str], datetime] = {}
    if recorded is not None:
        for kind in ("comments", "transcript"):
            for video_id, time in recorded.get(kind, {}).items():
                times[kind, video_id] = min(datetime.fromisoformat(time), started)
        return times
    for video in run["videos"]:
        video_id = str(video["details"]["video_id"])
        for kind, cached in (("comments", cache.load_comments(video_id)),
                             ("transcript", cache.load_transcript(video_id))):
            if cached is not None:
                times[kind, video_id] = min(cached.fetched_at, started)
    return times
