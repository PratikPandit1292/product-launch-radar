"""The daily 30-day deletion (NFR-07) of everything in the database and in `data/`.

Each command already cleans up what it uses, but only when it runs. `launch-radar run` calls
this every time, so old YouTube data goes even when no product is being monitored.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Protocol

from launch_radar import compare, evaluate, videoscore
from launch_radar.cache import DAILY_DAYS, RETENTION_DAYS, JsonCache
from launch_radar.collector import purge_old_runs
from launch_radar.db.backup import purge_old_backups
from launch_radar.extract import purge_old_extractions
from launch_radar.goldset import sheets_expired
from launch_radar.report import purge_old_reports

logger = logging.getLogger(__name__)

HAND_MADE = ("labelling", "fresh", "recheck")


class Purging(Protocol):
    def purge(self, now: datetime, days: int = RETENTION_DAYS) -> dict[str, int]: ...


def clean_up(store: Purging, data_dir: Path, now: datetime, days: int = DAILY_DAYS) -> int:
    """Delete YouTube data older than `days`. Returns how many rows, files and folders went.

    A file that cannot be deleted (open in another program) is logged and tried again next
    time. Raises `DatabaseError` if the database cannot be cleaned.
    """
    eval_dir = data_dir / "eval"
    cache = JsonCache(data_dir / "cache", clock=lambda: now)
    parts: list[tuple[str, Callable[[], int]]] = [
        # Run files before the cache: for older ones, only the cache knows the fetch times.
        ("runs", lambda: sum(purge_old_runs(data_dir / "runs", cache, now, days))),
        ("cache", lambda: cache.purge_older_than(days)),
        ("extractions", lambda: purge_old_extractions(data_dir / "extractions", now, days)),
        ("refreshed texts", lambda: evaluate.purge_old_refreshes(
            eval_dir / "refresh", now, days)),
        ("backups", lambda: purge_old_backups(data_dir / "backups", now)),
        ("logs", lambda: purge_old_reports(data_dir / "logs", now, days)),
    ]
    for prefix in (compare.FOLDER_PREFIX, evaluate.FOLDER_PREFIX, videoscore.FOLDER_PREFIX):
        parts.append((prefix, lambda prefix=prefix: len(  # type: ignore[misc]
            compare.purge_old_evals(eval_dir, now, days, prefix=prefix))))
    for folder in (data_dir / "reports").glob("*/"):
        parts.append((f"reports of {folder.name}",
                      lambda folder=folder: purge_old_reports(  # type: ignore[misc]
                          folder, now, days)))

    deleted = sum(store.purge(now, days).values())
    for name, purge in parts:
        try:
            deleted += purge()
        except OSError as exc:
            logger.warning("Clean-up of %s failed, tried again next time: %s", name, exc)
    for name in HAND_MADE:
        # These may hold labels that were never saved, so a person deletes them.
        if sheets_expired(eval_dir / name, now, days):
            logger.warning(
                "%s holds YouTube text that is about 30 days old or more. Save your labels "
                "if needed, then delete the folder (NFR-07)", eval_dir / name)
    return deleted
