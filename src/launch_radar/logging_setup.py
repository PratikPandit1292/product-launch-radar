"""Logging setup so every module logs in the same format."""

import logging

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        format=LOG_FORMAT,
    )
    logging.getLogger().setLevel(level.upper())
    # Alembic reports its inner steps as INFO; `launch-radar db` prints the result itself.
    logging.getLogger("alembic").setLevel(logging.WARNING)
