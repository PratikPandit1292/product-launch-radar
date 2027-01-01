"""Bringing the database back from a backup (M4 step 4, ADR-0003).

Everything is replaced in one transaction: either the whole backup is in, or nothing changed.
`pg_restore --clean` is not used, because it only removes tables the backup knows. One added
by a later migration would stay behind and block the next upgrade.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sqlalchemy import Engine

from launch_radar.cache import DAILY_DAYS
from launch_radar.db import known_versions, upgrade
from launch_radar.db.backup import (
    BackupError,
    connection_for,
    find_program,
    read_name,
    read_whole,
    run_program,
)
from launch_radar.db.store import Store

# A command that is still reading a table would make this wait for ever, so it gives up.
_EMPTY = """
SET client_min_messages = warning;
SET lock_timeout = '10s';
DO $$
DECLARE name text;
BEGIN
    FOR name IN SELECT format('%I.%I', schemaname, tablename)
                FROM pg_tables WHERE schemaname = 'public' LOOP
        EXECUTE 'DROP TABLE IF EXISTS ' || name || ' CASCADE';
    END LOOP;
END $$;
"""


@dataclass(frozen=True)
class BackupFile:
    path: Path
    made: datetime | None  # None: renamed, so its name does not tell
    version: str  # the last migration of its tables


def check_backup(path: Path) -> BackupFile:
    """Read the file without touching the database. Raises `BackupError` if it is not a whole
    backup of this project, or comes from a newer version of the code."""
    if not path.is_file():
        raise BackupError(f"no such file: {path}")
    pg_restore = find_program("pg_restore")
    try:
        read_whole(path)
        lines = run_program([pg_restore, "--data-only", "--table=alembic_version",
                             "--file=-", str(path)]).splitlines()
    except BackupError as exc:
        raise BackupError(f"{path} is not a readable backup ({exc})") from None
    start = next((n for n, line in enumerate(lines) if line.startswith("COPY ")), None)
    if start is None or len(lines) <= start + 1:
        raise BackupError(f"{path} is not a backup of this project")
    version = lines[start + 1].strip()
    if version not in known_versions():
        raise BackupError(f"{path} was made by newer code (tables version {version}). "
                          "Update the code first")
    named = read_name(path)
    return BackupFile(path, named.made if named else None, version)


def replace_database(url: str, backup: BackupFile, folder: Path) -> None:
    """Put the backup in place of everything in the database, all or nothing."""
    address, env = connection_for(url)
    # Unpacked first, so a damaged file is found before the database is touched. The clean-up
    # removes a `.tmp` file that a killed restore left here.
    script = folder / f"restore-{backup.path.stem}.tmp"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        run_program([find_program("pg_restore"), "--no-owner", "--no-privileges",
                     f"--file={script}", str(backup.path)])
        run_program([find_program("psql"), "--no-psqlrc", "--no-password", "--quiet",
                     "--single-transaction", "--set=ON_ERROR_STOP=1", f"--dbname={address}",
                     f"--command={_EMPTY}", f"--file={script}"], env)
    except OSError as exc:
        raise BackupError(f"could not write in {folder} ({type(exc).__name__})") from None
    finally:
        script.unlink(missing_ok=True)


def restore(
    engine: Engine, url: str, backup: BackupFile, folder: Path, now: datetime,
    progress: Callable[[str], None] = lambda line: None,
) -> None:
    """Replace the database, bring its tables up to date and delete what is due (NFR-07)."""
    replace_database(url, backup, folder)
    progress(f"Restored    : {backup.path}")
    upgrade(engine)
    deleted = sum(Store(engine).purge(now, DAILY_DAYS).values())
    progress(f"Clean-up    : {deleted} rows that are too old by now deleted")
