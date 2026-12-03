"""Logging setup so every module logs in the same format."""

import logging


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    logging.getLogger().setLevel(level.upper())