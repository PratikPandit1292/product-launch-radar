"""The PostgreSQL database (ADR-0003): connecting, building the tables, checking them.

    launch-radar db upgrade    # build the tables, or bring them up to date
    launch-radar db status     # which database, which version, how many rows
    launch-radar db backup     # save everything in data/backups (db/backup.py)
    launch-radar db restore    # bring a backup back (db/restore.py)
    launch-radar db import     # copy the JSON files from before M4 (db/importer.py)

The address comes from `DATABASE_URL` in `.env`. It holds a password, so every address that is
printed goes through `safe_url()`, and errors never repeat the driver's own message.
The other commands read and save through `db/store.py`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import URL, Connection, Engine, create_engine, func, inspect, make_url, select
from sqlalchemy.exc import ArgumentError, DBAPIError, OperationalError

from launch_radar.db.models import Base

DRIVER = "postgresql+psycopg"
CONNECT_TIMEOUT_S = 5
MIGRATIONS = Path(__file__).parent / "migrations"


class DatabaseError(Exception):
    """A plain, one-line message that never holds the password."""


class DatabaseUnavailableError(DatabaseError):
    """The database cannot be reached, so trying the next item is pointless."""


def parse_url(url: str) -> URL:
    """Read a `postgresql://...` address (with or without `+psycopg`)."""
    try:
        parsed = make_url(url.strip())
    except (ArgumentError, ValueError):
        raise DatabaseError(
            "DATABASE_URL is not a valid address (see .env.example). A special character in "
            "the password, such as @ : / or #, must be written in its %-form"
        ) from None
    if parsed.drivername not in ("postgresql", "postgres", DRIVER) or not parsed.database:
        raise DatabaseError("DATABASE_URL must look like postgresql+psycopg://user:password@"
                            "host:port/database (see .env.example)")
    return parsed.set(drivername=DRIVER)


def safe_url(url: URL) -> str:
    """The address for printing: password hidden, extra options (which may hold one) left out."""
    user = f"{url.username}:***@" if url.username else ""
    port = f":{url.port}" if url.port else ""
    return f"{user}{url.host or 'localhost'}{port}/{url.database}"


def connect(url: str) -> Engine:
    """An engine for the address. Nothing is contacted until it is first used."""
    return create_engine(
        parse_url(url), connect_args={"connect_timeout": CONNECT_TIMEOUT_S},
        hide_parameters=True,  # errors must not repeat comment text
    )


@contextmanager
def transaction(engine: Engine) -> Iterator[Connection]:
    """One transaction, with database errors turned into a plain `DatabaseError`."""
    try:
        with engine.begin() as connection:
            yield connection
    except OperationalError:
        raise DatabaseUnavailableError(
            f"cannot connect to {safe_url(engine.url)}. Is PostgreSQL running, and are the "
            "user, password and database name in DATABASE_URL right?"
        ) from None
    except DBAPIError as exc:
        kind = type(exc.orig).__name__
        raise DatabaseError(f"{safe_url(engine.url)} refused the change ({kind})") from None


def alembic_config(connection: Connection) -> Config:
    """Alembic settings in code (no alembic.ini), using an open connection."""
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS).replace("%", "%%"))
    config.attributes["connection"] = connection
    return config


def _scripts() -> ScriptDirectory:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS).replace("%", "%%"))
    return ScriptDirectory.from_config(config)


def _latest() -> str:
    return _scripts().get_current_head() or ""


def known_versions() -> set[str]:
    """Every table version this code can work with or bring up to date."""
    return {script.revision for script in _scripts().walk_revisions()}


@dataclass(frozen=True)
class DatabaseStatus:
    address: str  # password hidden
    version: str | None  # the last migration applied; None when no table exists yet
    latest: str  # the newest migration this code knows
    rows: dict[str, int]

    @property
    def up_to_date(self) -> bool:
        return self.version == self.latest


def _read_status(engine: Engine, connection: Connection) -> DatabaseStatus:
    existing = set(inspect(connection).get_table_names())
    rows = {
        table.name: connection.execute(select(func.count()).select_from(table)).scalar_one()
        for table in Base.metadata.sorted_tables
        if table.name in existing
    }
    version = MigrationContext.configure(connection).get_current_revision()
    return DatabaseStatus(safe_url(engine.url), version, _latest(), rows)


def status(engine: Engine) -> DatabaseStatus:
    with transaction(engine) as connection:
        return _read_status(engine, connection)


def require_up_to_date(engine: Engine) -> None:
    """Stop with a plain message unless the tables are the ones this code expects."""
    with transaction(engine) as connection:
        version = MigrationContext.configure(connection).get_current_revision()
    if version != _latest():
        raise DatabaseError("the database tables are not up to date. Run: launch-radar db upgrade")


def upgrade(engine: Engine) -> DatabaseStatus:
    """Apply every migration that is missing, all or nothing. Safe to run again."""
    with transaction(engine) as connection:
        command.upgrade(alembic_config(connection), "head")
        return _read_status(engine, connection)
