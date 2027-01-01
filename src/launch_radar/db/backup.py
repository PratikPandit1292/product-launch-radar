"""Backups of the whole database, made with PostgreSQL's own `pg_dump` (M4 step 4).

A backup holds YouTube text, so the 30-day deletion (NFR-07) covers it too. Its own age says
nothing: one made today may hold comments of four weeks ago. So its name tells when its oldest
YouTube data is due, and it is deleted then:

    data/backups/2027-01-01T13-50-11Z_delete-2027-01-12T11-52Z.dump
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

from launch_radar.cache import DAILY_DAYS
from launch_radar.db import CONNECT_TIMEOUT_S, DatabaseError, parse_url

KEEP_BACKUPS = 7
DUMP_TIMEOUT_S = 600
_MADE = "%Y-%m-%dT%H-%M-%SZ"
_DELETE = "%Y-%m-%dT%H-%MZ"
_NAME = re.compile(r"(?P<made>[^_]+)_(?:delete-(?P<delete>[^_]+)|no-youtube-data)\.dump")

# Writes a backup of the database at this address to this file, and checks it can be read.
Dump = Callable[[str, Path], None]


class BackupError(Exception):
    """A plain, one-line message that never holds the password."""


class BackupStore(Protocol):
    def purge(self, now: datetime, days: int) -> dict[str, int]: ...
    def oldest_youtube_data(self) -> datetime | None: ...


@dataclass(frozen=True)
class Backup:
    path: Path
    made: datetime
    delete_at: datetime | None  # None: it holds no YouTube data

    @property
    def size_mb(self) -> float:
        return self.path.stat().st_size / 1_000_000


def read_name(path: Path) -> Backup | None:
    found = _NAME.fullmatch(path.name)
    if found is None:
        return None
    try:
        made = datetime.strptime(found["made"], _MADE).replace(tzinfo=UTC)
        delete = found["delete"]
        return Backup(path, made, None if delete is None else
                      datetime.strptime(delete, _DELETE).replace(tzinfo=UTC))
    except ValueError:
        return None


def list_backups(folder: Path) -> list[Backup]:
    """Newest first. Files with any other name are not ours and are left alone."""
    found = [backup for path in folder.glob("*.dump") if (backup := read_name(path))]
    return sorted(found, key=lambda backup: backup.made, reverse=True)


def _made_today(backup: Backup, now: datetime) -> bool:
    return backup.made.astimezone().date() == now.astimezone().date()


def _same(path: Path, other: Path | None) -> bool:
    return other is not None and path.resolve() == other.resolve()


def purge_old_backups(folder: Path, now: datetime, spare: Path | None = None) -> int:
    """Delete the backups whose YouTube data is due, and unfinished ones. Returns how many.

    One made today stays until tomorrow, still within the 30 days. Otherwise, with data of
    nearly 29 days in the database, tonight's second start would delete the only backup.
    """
    old = [b.path for b in list_backups(folder)
           if b.delete_at is not None and b.delete_at <= now and not _made_today(b, now)
           and not _same(b.path, spare)]
    old += folder.glob("*.tmp")
    for path in old:
        path.unlink()
    return len(old)


def make_backup(
    store: BackupStore, url: str, folder: Path, now: datetime, dump: Dump,
    spare: Path | None = None,
) -> Backup:
    """One new backup; then the due ones and all but the newest `KEEP_BACKUPS` go, except
    `spare`: the file that is about to be restored.
    Raises `BackupError` or `DatabaseError`."""
    store.purge(now, DAILY_DAYS)  # what is due already must not get into a new file
    oldest = store.oldest_youtube_data()
    delete_at = oldest + timedelta(days=DAILY_DAYS) if oldest is not None else None
    until = f"delete-{delete_at.astimezone(UTC):{_DELETE}}" if delete_at else "no-youtube-data"
    path = folder / f"{now.astimezone(UTC):{_MADE}}_{until}.dump"
    unfinished = path.with_suffix(".tmp")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        try:
            dump(url, unfinished)
            os.replace(unfinished, path)
        finally:
            unfinished.unlink(missing_ok=True)
        purge_old_backups(folder, now, spare)
        for extra in list_backups(folder)[KEEP_BACKUPS:]:
            if not _same(extra.path, spare):
                extra.path.unlink()
    except OSError as exc:
        raise BackupError(f"could not write in {folder} ({type(exc).__name__})") from None
    return Backup(path, now, delete_at)


def daily_backup(
    store: BackupStore, url: str, folder: Path, now: datetime, dump: Dump
) -> Backup | None:
    """Today's backup, or None if there is one already."""
    if any(_made_today(backup, now) for backup in list_backups(folder)):
        return None
    return make_backup(store, url, folder, now, dump)


# --- PostgreSQL's own programs ----------------------------------------------------


def find_program(name: str) -> str:
    """Where `pg_dump` or `pg_restore` is. The Windows installer does not put them on the
    PATH, so its folder is searched too, newest version first."""
    found = shutil.which(name)
    if found:
        return found
    installed = Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "PostgreSQL"
    versions = [p for p in installed.glob(f"*/bin/{name}.exe") if p.parts[-3].isdigit()]
    if not versions:
        raise BackupError(f"{name} was not found. It comes with PostgreSQL")
    return str(max(versions, key=lambda p: int(p.parts[-3])))


def connection_for(url: str) -> tuple[str, dict[str, str]]:
    """The address without its password, and the environment that holds the password: other
    programs can see a command line, but not this environment."""
    parsed = parse_url(url)
    password = parsed.password or parsed.query.get("password")
    address = parsed.set(drivername="postgresql").difference_update_query(["password"])
    # `set(password=None)` would change nothing, so the address is built again without it.
    address = address._replace(password=None)
    env = {**os.environ, "PGCONNECT_TIMEOUT": str(CONNECT_TIMEOUT_S)}
    if password:
        env["PGPASSWORD"] = str(password)
    return address.render_as_string(hide_password=False), env


def run_program(command: list[str], env: dict[str, str] | None = None) -> str:
    """What the program printed. Raises `BackupError` with its own first error line."""
    name = Path(command[0]).stem
    try:
        done = subprocess.run(
            command, env=env, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
            errors="replace", timeout=DUMP_TIMEOUT_S, check=False,
            # The scheduled run has no window, so Windows would open one for this program.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BackupError(f"{name} could not run ({type(exc).__name__})") from None
    if done.returncode != 0:
        lines = [line.strip() for line in done.stderr.splitlines() if line.strip()]
        errors = [line for line in lines if re.search(r"(?i)\b(error|fatal):", line)]
        raise BackupError(next(iter(errors or lines), f"{name} failed without a reason"))
    return done.stdout


def read_whole(path: Path) -> None:
    """Unpack the whole backup into nothing. Its table of contents alone (`--list`) is at the
    start, so that would not notice a file that was cut off."""
    run_program([find_program("pg_restore"), f"--file={os.devnull}", str(path)])


def pg_dump(url: str, path: Path) -> None:
    try:
        address, env = connection_for(url)
    except DatabaseError as exc:
        raise BackupError(str(exc)) from None
    run_program([find_program("pg_dump"), "--format=custom", "--no-owner", "--no-privileges",
                 "--no-password", f"--file={path}", f"--dbname={address}"], env)
    read_whole(path)
