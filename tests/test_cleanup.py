import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from launch_radar import cleanup
from launch_radar.cache import DAILY_DAYS
from launch_radar.cleanup import clean_up

NOW = datetime(2027, 3, 1, 13, 30, tzinfo=UTC)
OLD = NOW - timedelta(days=DAILY_DAYS, minutes=1)
NEW = NOW - timedelta(days=DAILY_DAYS) + timedelta(minutes=1)


class FakeStore:
    def __init__(self) -> None:
        self.asked: list[tuple[datetime, int]] = []

    def purge(self, now: datetime, days: int = 30) -> dict[str, int]:
        self.asked.append((now, days))
        return {"comments": 5, "videos": 2}


def fill(data: Path, at: datetime) -> list[Path]:
    """One of everything the clean-up may delete, all made at the same time."""
    name = at.strftime("%Y%m%dT%H%M%SZ")
    run = {"summary": {"started_at": at.isoformat()}, "videos": []}
    files = {
        f"runs/phone-x/{name}.json": run,
        f"cache/comments/{'a' if at == OLD else 'b'}aaaaaaaaaa.json":
            {"fetched_at": at.isoformat()},
        f"extractions/phone-x/{name}.json": {"created_at": at.isoformat()},
        f"eval/refresh/phone-x/{name}.json": run,
        f"eval/compare-{name}/x.json": {},
        f"eval/accuracy-{name}/x.json": {},
        f"eval/videoscore-{name}/x.json": {},
        f"reports/phone-x/{name}.md": {},
        f"logs/{name}.log": {},
        f"backups/2027-01-31T00-00-00Z_delete-{at + timedelta(days=DAILY_DAYS):%Y-%m-%dT%H-%MZ}"
        ".dump": {},
    }
    for path, content in files.items():
        (data / path).parent.mkdir(parents=True, exist_ok=True)
        (data / path).write_text(json.dumps(content), encoding="utf-8")
        os.utime(data / path, (at.timestamp(), at.timestamp()))
    return [data / path for path in files]


def test_old_data_goes_and_newer_data_stays(tmp_path: Path) -> None:
    old, new = fill(tmp_path, OLD), fill(tmp_path, NEW)
    store = FakeStore()
    deleted = clean_up(store, tmp_path, NOW)
    assert [p for p in old if p.exists()] == []
    assert [p for p in new if not p.exists()] == []
    assert deleted == 7 + len(old)
    assert store.asked == [(NOW, DAILY_DAYS)]


def test_nothing_gets_older_than_30_days_before_the_next_daily_clean_up() -> None:
    assert DAILY_DAYS + 1 == 30


def test_an_empty_data_folder_is_fine(tmp_path: Path) -> None:
    assert clean_up(FakeStore(), tmp_path / "missing", NOW) == 7


def test_hand_labelled_sheets_are_never_deleted_only_reported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for name, at in (("labelling", OLD), ("fresh", NEW)):
        folder = tmp_path / "eval" / name
        folder.mkdir(parents=True)
        (folder / "made.json").write_text(json.dumps({"made_at": at.isoformat()}))
        (folder / "comments.csv").write_text("label\npositive\n")
    with caplog.at_level(logging.WARNING):
        clean_up(FakeStore(), tmp_path, NOW)
    assert (tmp_path / "eval/labelling/comments.csv").exists()
    assert (tmp_path / "eval/fresh/comments.csv").exists()
    assert "labelling" in caplog.text
    assert "fresh" not in caplog.text


def test_a_file_in_use_does_not_stop_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def in_use(*args: object) -> tuple[int, int]:
        raise PermissionError("open in another program")

    old = fill(tmp_path, OLD)
    monkeypatch.setattr(cleanup, "purge_old_runs", in_use)
    clean_up(FakeStore(), tmp_path, NOW)
    assert [p.parts[-3] for p in old if p.exists()] == ["runs"]
    assert "Clean-up of runs failed" in caplog.text
