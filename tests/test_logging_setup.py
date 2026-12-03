import logging

from launch_radar.logging_setup import setup_logging


def test_setup_logging_sets_root_level() -> None:
    setup_logging("DEBUG")
    assert logging.getLogger().level == logging.DEBUG