import io
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from sqlalchemy import Engine, text

from launch_radar.cli import EXIT_FAILED, EXIT_OK, EXIT_USAGE, main
from launch_radar.config import Settings
from launch_radar.db import alembic_config, connect, known_versions, status
from launch_radar.db.backup import (
    KEEP_BACKUPS,
    Backup,
    BackupError,
    list_backups,
    make_backup,
    pg_dump,
)
from launch_radar.db.restore import check_backup
from launch_radar.db.store import Store
from launch_radar.window import Window
from test_backup import address, contents, fake_dump
from test_store import DAY1, analysis, run, video

MADE = DAY1 + timedelta(hours=2)
LATER = DAY1 + timedelta(days=1)


class Restore:
    """A test database with a real backup of it, changed after the backup was made."""

    def __init__(self, engine: Engine, data: Path) -> None:
        self.engine = engine
        self.data = data
        self.folder = data / "backups"
        self.store = Store(engine)
        self.store.save_run(run(DAY1, video(transcript="बहुत अच्छा 😅")))
        self.store.save_video_extraction(analysis(DAY1))
        self.saved = contents(engine)
        self.backup: Backup = make_backup(
            self.store, address(engine), self.folder, MADE, pg_dump)
        self.store.save_run(run(DAY1 + timedelta(hours=5), video("bbbbbbbbbb2")))
        self.store.watch_product("Car Y", Window.from_launch(DAY1.date()))
        self.changed = contents(engine)

    def __call__(
        self, *argv: str, file: Path | None = None, now: datetime = LATER,
        dump: Callable[[str, Path], None] = pg_dump,
    ) -> tuple[int, str]:
        out = io.StringIO()
        code = main(
            ["db", "restore", str(file or self.backup.path), "--data", str(self.data), *argv],
            load_settings=lambda: Settings(database_url=address(self.engine)),
            out=out, err=out, clock=lambda: now, dump=dump)
        assert not list(self.folder.glob("*.tmp"))  # it would hold YouTube text
        return code, out.getvalue()


@pytest.fixture
def restore(built_db: Engine, tmp_path: Path) -> Restore:
    return Restore(built_db, tmp_path / "data")


def test_backup_wipe_restore_gives_every_row_back(restore: Restore) -> None:
    with restore.engine.begin() as db:
        db.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    code, output = restore("--yes")
    assert code == EXIT_OK, output
    assert contents(restore.engine) == restore.saved
    assert "Safety copy" not in output  # there was nothing to save
    # New rows still get new numbers, so the database can be used as before.
    restore.store.save_run(run(LATER, video("bbbbbbbbbb2")))


def test_without_yes_nothing_changes(restore: Restore) -> None:
    code, output = restore()
    assert code == EXIT_OK
    assert f"Backup from : {MADE.astimezone():%Y-%m-%d %H:%M}" in output
    assert "Nothing was changed" in output
    assert contents(restore.engine) == restore.changed
    assert len(list_backups(restore.folder)) == 1


def test_a_restore_can_itself_be_undone(restore: Restore) -> None:
    code, output = restore("--yes")
    assert code == EXIT_OK, output
    assert contents(restore.engine) == restore.saved
    safety = list_backups(restore.folder)[0]
    assert str(safety.path) in output
    assert restore("--yes", file=safety.path, now=LATER + timedelta(minutes=5))[0] == EXIT_OK
    assert contents(restore.engine) == restore.changed


def test_the_safety_backup_never_deletes_the_file_to_restore(restore: Restore) -> None:
    for n in range(1, KEEP_BACKUPS + 1):
        make_backup(restore.store, "x", restore.folder, MADE + timedelta(minutes=n), fake_dump)
    assert not restore.backup.path.exists()  # as the oldest of 8 it goes

    restore.backup = make_backup(
        restore.store, address(restore.engine), restore.folder, MADE, pg_dump,
        spare=restore.backup.path)
    code, output = restore("--yes")
    assert code == EXIT_OK, output
    assert restore.backup.path.exists()


def test_data_that_is_too_old_by_now_does_not_come_back(restore: Restore) -> None:
    code, output = restore("--yes", now=DAY1 + timedelta(days=40))
    assert code == EXIT_OK, output
    after = contents(restore.engine)
    assert (after["comments"], after["transcripts"], after["extractions"]) == ([], [], [])
    assert len(after["runs"]) == 1


def test_a_failure_halfway_changes_nothing(
    restore: Restore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import launch_radar.db.restore as module

    real = module.run_program

    def add_an_error(command: list[str], env: dict[str, str] | None = None) -> str:
        printed = real(command, env)
        for part in command:
            if part.startswith("--file=") and part.endswith(".tmp"):
                with Path(part.removeprefix("--file=")).open("a", encoding="utf-8") as script:
                    script.write("\nSELECT no_such_function();\n")
        return printed

    monkeypatch.setattr(module, "run_program", add_an_error)
    code, output = restore("--yes")
    assert code == EXIT_FAILED
    assert "no_such_function" in output
    assert contents(restore.engine) == restore.changed


def test_a_damaged_or_foreign_file_changes_nothing(restore: Restore, tmp_path: Path) -> None:
    whole = restore.backup.path.read_bytes()
    bad = tmp_path / "bad.dump"
    for content in (b"", b"not a backup", whole[: len(whole) // 2], whole[:-200]):
        bad.write_bytes(content)
        code, output = restore("--yes", file=bad)
        assert (code, output.count("\n")) == (EXIT_FAILED, 1), output
    assert restore("--yes", file=tmp_path / "missing.dump")[0] == EXIT_FAILED
    assert contents(restore.engine) == restore.changed


def test_a_renamed_backup_still_works(restore: Restore, tmp_path: Path) -> None:
    mine = tmp_path / "my copy.dump"
    mine.write_bytes(restore.backup.path.read_bytes())
    code, output = restore("--yes", file=mine)
    assert code == EXIT_OK, output
    assert "Backup from : unknown" in output
    assert contents(restore.engine) == restore.saved


def test_old_tables_are_brought_up_to_date_and_later_ones_go(
    built_db: Engine, tmp_path: Path
) -> None:
    oldest = min(known_versions())
    with built_db.begin() as db:
        command.downgrade(alembic_config(db), oldest)
    path = tmp_path / "old.dump"
    pg_dump(address(built_db), path)
    assert check_backup(path).version == oldest
    with built_db.begin() as db:
        command.upgrade(alembic_config(db), "head")
        db.execute(text("CREATE TABLE from_a_later_migration (id int)"))
    out = io.StringIO()
    code = main(["db", "restore", str(path), "--yes", "--data", str(tmp_path)], out=out, err=out,
                load_settings=lambda: Settings(database_url=address(built_db)))
    assert code == EXIT_OK, out.getvalue()
    assert status(built_db).up_to_date
    with built_db.connect() as db:
        assert db.scalar(text("SELECT to_regclass('from_a_later_migration')")) is None


def test_a_backup_from_newer_code_is_refused(restore: Restore, tmp_path: Path) -> None:
    with restore.engine.begin() as db:
        db.execute(text("UPDATE alembic_version SET version_num = '9999'"))
    path = tmp_path / "newer.dump"
    pg_dump(address(restore.engine), path)
    with pytest.raises(BackupError, match="made by newer code"):
        check_backup(path)


def test_it_stops_when_the_safety_backup_fails(restore: Restore) -> None:
    def breaks(url: str, path: Path) -> None:
        raise BackupError("disk full")

    code, output = restore("--yes", dump=breaks)
    assert code == EXIT_FAILED
    assert "nothing was changed" in output
    assert "--no-safety-backup" in output
    assert contents(restore.engine) == restore.changed
    assert restore("--yes", "--no-safety-backup", dump=breaks)[0] == EXIT_OK
    assert contents(restore.engine) == restore.saved


def test_it_waits_for_no_run_and_no_reader(
    restore: Restore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import launch_radar.db.restore as module

    other = connect(address(restore.engine))
    try:
        with Store(other).run_lock():
            code, output = restore("--yes")
        assert code == EXIT_FAILED
        assert "is busy" in output

        monkeypatch.setattr(module, "_EMPTY", module._EMPTY.replace("10s", "100ms"))
        with other.begin() as reader:
            reader.execute(text("SELECT * FROM products"))
            code, output = restore("--yes")
        assert code == EXIT_FAILED
        assert "lock timeout" in output
    finally:
        other.dispose()
    assert contents(restore.engine) == restore.changed


@pytest.mark.parametrize("argv", [
    ["restore"], ["restore", "x.dump"], ["status", "x.dump"], ["backup", "--yes"]])
def test_usage_errors(argv: list[str]) -> None:
    out = io.StringIO()
    code = main(["db", *argv], load_settings=lambda: Settings(), out=out, err=out,
                clock=lambda: datetime.now(UTC))
    assert code == EXIT_USAGE
    assert out.getvalue().startswith("Error: ")


def test_an_unreachable_database_is_one_line(
    restore: Restore, monkeypatch: pytest.MonkeyPatch
) -> None:
    out: Any = io.StringIO()
    code = main(["db", "restore", str(restore.backup.path), "--yes"], out=out, err=out,
                load_settings=lambda: Settings(
                    database_url="postgresql://radar:s3cret@127.0.0.1:1/lr"))
    assert code == EXIT_FAILED
    assert "cannot connect" in out.getvalue()
    assert "s3cret" not in out.getvalue()
