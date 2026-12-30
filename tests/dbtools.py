"""Where the database tests may run: only a throwaway database whose name ends in `_test`."""

import os
from collections.abc import Mapping

import pytest

from launch_radar.db import parse_url


def require_test_database(url: str) -> str:
    """The tests delete every table, so any other database is refused."""
    name = parse_url(url).database or ""
    if not name.endswith("_test"):
        raise RuntimeError(f"refusing to run tests on {name!r}: the name must end in _test")
    return url


def test_database_url(env: Mapping[str, str] = os.environ) -> str:
    """`TEST_DATABASE_URL` from the terminal (never `.env`, never `DATABASE_URL`)."""
    url = env.get("TEST_DATABASE_URL", "")
    if not url:
        message = "TEST_DATABASE_URL is not set, so the database tests cannot run"
        if env.get("REQUIRE_DB_TESTS"):
            pytest.fail(message)
        pytest.skip(message)
    return require_test_database(url)


test_database_url.__test__ = False  # type: ignore[attr-defined]  # a helper, not a test
