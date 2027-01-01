import io
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, text

from launch_radar.cache import DAILY_DAYS, RETENTION_DAYS
from launch_radar.cli import EXIT_FAILED, EXIT_OK, main
from launch_radar.config import Settings
from launch_radar.db import backup as backup_module
from launch_radar.db.backup import (
    KEEP_BACKUPS,
    BackupError,
    connection_for,
    daily_backup,
    find_program,
    list_backups,
    make_backup,
    pg_dump,
    purge_old_backups,
    run_program,
)
from launch_radar.db.models import Base
from launch_radar.db.store import Store
from test_store import DAY1, analysis, run, video

NOW = datetime(2027, 1, 20, 19).astimezone(UTC)  # 19:00 on this computer


class FakeStore:
    def __init__(self, oldest: datetime | None = NOW - timedelta(days=10)) -> None:
        self.oldest = oldest
        self.calls: list[Any] = []

    def purge(self, now: datetime, days: int) -> dict[str, int]:
        self.calls.append(("purge", days))
        return {}

    def oldest_youtube_data(self) -> datetime | None:
        self.calls.append("oldest")
        return self.oldest


def fake_dump(url: str, path: Path) -> None:
    path.write_text(f"backup of {url}")


def make(folder: Path, now: datetime = NOW, oldest: datetime | None = None) -> Path:
    store = FakeStore(oldest or now - timedelta(days=10))
    return make_backup(store, "db", folder, now, fake_dump).path


# --- the deletion rule ---------------------------------------------------------------


def test_the_name_says_when_the_oldest_data_is_due(tmp_path: Path) -> None:
    store = FakeStore(datetime(2027, 1, 1, 9, 30, 59, tzinfo=UTC))
    made = make_backup(store, "db", tmp_path / "new", datetime(
        2027, 1, 20, 13, 30, 5, tzinfo=UTC), fake_dump)
    assert made.path.name == "2027-01-20T13-30-05Z_delete-2027-01-30T09-30Z.dump"
    assert store.calls == [("purge", DAILY_DAYS), "oldest"]  # due data never gets in
    assert [b.path for b in list_backups(tmp_path / "new")] == [made.path]


def test_a_backup_goes_when_its_data_is_due_not_when_it_is_old(tmp_path: Path) -> None:
    path = make(tmp_path)  # its oldest data is 10 days old, so 19 days are left
    due = NOW + timedelta(days=DAILY_DAYS - 10)
    assert purge_old_backups(tmp_path, due - timedelta(minutes=1)) == 0
    assert path.exists()
    assert purge_old_backups(tmp_path, due) == 1
    assert not path.exists()


def test_tonights_backup_survives_the_second_start_but_never_30_days(tmp_path: Path) -> None:
    fetched = NOW - timedelta(days=DAILY_DAYS) + timedelta(minutes=5)
    path = make(tmp_path, oldest=fetched)
    assert purge_old_backups(tmp_path, NOW + timedelta(hours=4)) == 0
    tomorrow = NOW + timedelta(days=1)
    assert tomorrow - fetched < timedelta(days=RETENTION_DAYS)
    assert purge_old_backups(tmp_path, tomorrow) == 1
    assert not path.exists()


def test_without_youtube_data_only_the_number_counts(tmp_path: Path) -> None:
    made = make_backup(FakeStore(None), "db", tmp_path, NOW, fake_dump)
    assert made.path.name.endswith("_no-youtube-data.dump")
    assert purge_old_backups(tmp_path, NOW + timedelta(days=900)) == 0


def test_the_newest_7_are_kept_and_other_files_are_left_alone(tmp_path: Path) -> None:
    (tmp_path / "my own copy.dump").write_text("mine")
    (tmp_path / "2027_delete-soon.dump").write_text("mine too")
    paths = [make(tmp_path, NOW + timedelta(days=n)) for n in range(KEEP_BACKUPS + 2)]
    assert [b.path for b in list_backups(tmp_path)] == paths[:1:-1]
    assert len(list(tmp_path.glob("*"))) == KEEP_BACKUPS + 2


def test_one_backup_a_day(tmp_path: Path) -> None:
    assert daily_backup(FakeStore(), "db", tmp_path, NOW, fake_dump) is not None
    assert daily_backup(FakeStore(), "db", tmp_path, NOW + timedelta(hours=4), fake_dump) is None
    assert daily_backup(FakeStore(), "db", tmp_path, NOW + timedelta(days=1), fake_dump)


def test_a_failed_backup_leaves_the_older_ones_and_no_half_file(tmp_path: Path) -> None:
    older = make(tmp_path, NOW - timedelta(days=1))

    def breaks(url: str, path: Path) -> None:
        path.write_text("half")
        raise BackupError("disk full")

    with pytest.raises(BackupError):
        make_backup(FakeStore(), "db", tmp_path, NOW, breaks)
    assert list(tmp_path.iterdir()) == [older]


def test_a_half_file_of_a_killed_run_is_cleaned_up(tmp_path: Path) -> None:
    (tmp_path / "2027-01-20T13-30-05Z_delete-2027-01-30T09-30Z.tmp").write_text("half")
    assert purge_old_backups(tmp_path, NOW) == 1
    assert purge_old_backups(tmp_path / "missing", NOW) == 0


def test_a_folder_that_cannot_be_written_is_one_line(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("")
    with pytest.raises(BackupError, match="could not write in"):
        make(tmp_path / "file")


# --- PostgreSQL's programs -------------------------------------------------------------


def test_the_password_goes_into_the_environment_only() -> None:
    for url in ("postgresql+psycopg://me:p%40ss@db:5433/lr?sslmode=require",
                "postgresql://me@db:5433/lr?sslmode=require&password=p%40ss"):
        address, env = connection_for(url)
        assert address == "postgresql://me@db:5433/lr?sslmode=require"
        assert env["PGPASSWORD"] == "p@ss"


def test_a_program_outside_the_path_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(backup_module.shutil, "which", lambda name: None)
    monkeypatch.setenv("PROGRAMFILES", str(tmp_path))
    with pytest.raises(BackupError, match="pg_dump was not found"):
        find_program("pg_dump")
    for version in ("9", "18", "pgAdmin"):
        folder = tmp_path / "PostgreSQL" / version / "bin"
        folder.mkdir(parents=True)
        (folder / "pg_dump.exe").write_text("")
    assert Path(find_program("pg_dump")).parts[-3] == "18"


@pytest.mark.parametrize(("result", "message"), [
    (subprocess.CompletedProcess([], 1, "", "pg_dump: error: no\ndetail"), "^pg_dump: error: no$"),
    (subprocess.CompletedProcess([], 1, "", ""), "failed without a reason"),
    (subprocess.TimeoutExpired("pg_dump", 1), "could not run"), (OSError(), "could not run")])
def test_program_problems_are_one_line(
    monkeypatch: pytest.MonkeyPatch, result: Any, message: str
) -> None:
    def fake(*args: Any, **options: Any) -> Any:
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(backup_module.subprocess, "run", fake)
    with pytest.raises(BackupError, match=message):
        run_program(["pg_dump"], {})


# --- with a real database --------------------------------------------------------------


def address(engine: Engine) -> str:
    return engine.url.render_as_string(hide_password=False)


def contents(engine: Engine) -> dict[str, list[Any]]:
    with engine.connect() as db:
        return {t.name: [tuple(row) for row in db.execute(
            t.select().order_by(*t.primary_key.columns))] for t in Base.metadata.sorted_tables}


def test_a_real_backup_brings_everything_back(built_db: Engine, tmp_path: Path) -> None:
    store = Store(built_db)
    store.save_run(run(DAY1, video(transcript="बहुत अच्छा 😅")))
    store.save_video_extraction(analysis(DAY1))
    before = contents(built_db)
    assert before["comments"] and before["extractions"]

    made = make_backup(store, address(built_db), tmp_path, DAY1 + timedelta(days=1), pg_dump)
    assert made.delete_at == DAY1 + timedelta(days=DAILY_DAYS)
    with built_db.begin() as db:
        db.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    target, env = connection_for(address(built_db))
    run_program([find_program("pg_restore"), "--no-owner", f"--dbname={target}",
                 str(made.path)], env)
    assert contents(built_db) == before


def test_the_oldest_data_of_every_table_counts(built_db: Engine) -> None:
    store = Store(built_db)
    assert store.oldest_youtube_data() is None
    store.save_video_extraction(analysis(DAY1))
    assert store.oldest_youtube_data() == DAY1
    earlier = DAY1 - timedelta(days=3)
    store.save_run(run(DAY1, video()), {("comments", "aaaaaaaaaa1"): earlier})
    assert store.oldest_youtube_data() == earlier
    store.purge(DAY1 + timedelta(days=40))
    assert store.oldest_youtube_data() is None  # the run itself stays, without its video IDs


def test_pg_dump_errors_hide_the_password(tmp_path: Path) -> None:
    with pytest.raises(BackupError) as error:
        pg_dump("postgresql://radar:s3cret@127.0.0.1:1/lr", tmp_path / "x")
    assert "s3cret" not in str(error.value)


def run_db_cli(engine: Engine, data: Path, action: str, dump: Any = fake_dump) -> tuple[int, str]:
    out = io.StringIO()
    code = main(["db", action, "--data", str(data)], out=out, err=out, clock=lambda: NOW,
                load_settings=lambda: Settings(database_url=address(engine)), dump=dump)
    return code, out.getvalue()


def test_db_backup_and_status(built_db: Engine, tmp_path: Path) -> None:
    assert "Last backup : none yet" in run_db_cli(built_db, tmp_path, "status")[1]
    Store(built_db).save_run(run(NOW - timedelta(days=9), video()))
    code, output = run_db_cli(built_db, tmp_path, "backup")
    assert code == EXIT_OK
    assert "Kept until  : 2027-02-09 at most" in output
    assert "Last backup : 2027-01-20 19:00, 1 kept" in run_db_cli(built_db, tmp_path, "status")[1]


def test_db_backup_failure_exits_1(built_db: Engine, tmp_path: Path) -> None:
    def breaks(url: str, path: Path) -> None:
        raise BackupError("pg_dump was not found")

    assert run_db_cli(built_db, tmp_path, "backup", breaks) == (
        EXIT_FAILED, "Error: pg_dump was not found\n")
