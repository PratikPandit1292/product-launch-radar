import pytest

from launch_radar.config import Settings


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    settings = Settings.from_env()
    assert settings.log_level == "INFO"
    assert settings.youtube_api_key == ""


def test_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("YOUTUBE_API_KEY", "abc123")
    settings = Settings.from_env()
    assert settings.log_level == "DEBUG"
    assert settings.youtube_api_key == "abc123"