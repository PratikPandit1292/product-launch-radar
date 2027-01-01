"""`launch-radar db import`: copy the JSON files from before M4 into the database.

Safe to repeat, and it never replaces newer rows with older files. The files are only read.
An unreadable file is listed and skipped (FR-07). Totals are not imported, because
`launch-radar totals` rebuilds them for free. Data past the 30 days is deleted again at the
end (NFR-07).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from launch_radar.cache import JsonCache
from launch_radar.db import DatabaseError, DatabaseUnavailableError
from launch_radar.db.store import FetchTimes, Store, parse_time

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data")


@dataclass(frozen=True)
class ImportResult:
    counts: dict[str, int]  # files copied per kind, plus `comment_labels`
    kept: list[str]  # files left out because the database already has something newer
    skipped: list[str]  # "file: reason"
    purged: dict[str, int]


def _fetch_times(record: dict[str, Any], cache: JsonCache) -> FetchTimes:
    """Run files do not say when cached parts were really fetched; the cache files do. Never
    later than the start of the run, so nothing is kept longer than it may be."""
    started = parse_time(record["summary"]["started_at"])
    times: dict[tuple[str, str], datetime] = {}
    for video in record["videos"]:
        video_id = str(video["details"]["video_id"])
        for kind, cached in (("comments", cache.load_comments(video_id)),
                             ("transcript", cache.load_transcript(video_id))):
            if cached is not None and started is not None:
                times[kind, video_id] = min(cached.fetched_at, started)
    return times


class Importer:
    def __init__(self, store: Store, data_dir: Path = DEFAULT_DATA_DIR,
                 clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self._store = store
        self._data = data_dir
        self._cache = JsonCache(data_dir / "cache")
        self._clock = clock
        self._counts: Counter[str] = Counter()
        self._kept: list[str] = []
        self._skipped: list[str] = []

    def run(self) -> ImportResult:
        # Runs first: extractions take their date and sponsorship from the saved video.
        self._each("runs/*/*.json", self._run_file)
        self._each("extractions/*/*.json", self._extraction_file)
        self._each("topics/*.json", self._topics_file)
        self._each("reports/*/cards.json", self._cards_file)
        purged = self._store.purge(self._clock())
        return ImportResult(dict(self._counts), self._kept, self._skipped, purged)

    def _each(self, pattern: str, save: Callable[[Path, dict[str, Any]], None]) -> None:
        for path in sorted(self._data.glob(pattern)):  # run file names are times: oldest first
            try:
                save(path, json.loads(path.read_text(encoding="utf-8")))
            except DatabaseUnavailableError:
                raise
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                self._skip(path, f"not a readable file ({type(exc).__name__})")
            except DatabaseError as exc:
                self._skip(path, str(exc))

    def _skip(self, path: Path, reason: str) -> None:
        logger.warning("%s: skipped, %s", path, reason)
        self._skipped.append(f"{path.as_posix()}: {reason}")

    def _run_file(self, path: Path, record: dict[str, Any]) -> None:
        self._store.save_run(record, _fetch_times(record, self._cache))
        self._counts["runs"] += 1

    def _extraction_file(self, path: Path, record: dict[str, Any]) -> None:
        if record["source_type"] == "comments":
            self._counts["comment_labels"] += self._store.save_comment_labels(record)
            self._counts["comment_files"] += 1
        else:
            self._store.save_video_extraction(record)
            self._counts["video_extractions"] += 1

    def _topics_file(self, path: Path, record: dict[str, Any]) -> None:
        saved = self._store.load_topic_map(str(record["product"]))
        if saved is not None and saved["updated_at"] > _utc(record["updated_at"]):
            self._kept.append(path.as_posix())
            return
        self._store.save_topic_map(record)
        self._counts["topic_maps"] += 1

    def _cards_file(self, path: Path, record: dict[str, Any]) -> None:
        product, cards = str(record["product"]), list(record["cards"])
        saved = [str(c["created_at"]) for c in self._store.load_cards(product)]
        if saved and max(saved) > max((_utc(c["created_at"]) for c in cards), default=""):
            self._kept.append(path.as_posix())
            return
        self._store.save_cards(product, cards)
        self._counts["report_cards"] += len(cards)


def _utc(value: Any) -> str:
    time = parse_time(value)
    if time is None:
        raise ValueError(f"not a time: {value!r}")
    return time.astimezone(UTC).isoformat()
