from collections.abc import Iterator

import pytest
from sqlalchemy import Connection, Engine, text

import dbtools
from launch_radar.db import connect, upgrade


def empty(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA public CASCADE"))
        connection.execute(text("CREATE SCHEMA public"))


@pytest.fixture
def empty_db() -> Iterator[Engine]:
    """The test database with no tables."""
    engine = connect(dbtools.test_database_url())
    empty(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def built_db(empty_db: Engine) -> Engine:
    """The test database with every table, all empty."""
    upgrade(empty_db)
    return empty_db


@pytest.fixture
def db(built_db: Engine) -> Iterator[Connection]:
    """A connection to a freshly built test database."""
    with built_db.connect() as connection:
        yield connection
