import os
from pathlib import Path

import pytest

from launch_radar.config import Settings


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Never touch the developer's real .env or terminal settings in these tests."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)


def write_env(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults() -> None:
    settings = Settings.from_env()
    assert settings.log_level == "INFO"
    assert settings.youtube_api_key == ""
    assert settings.groq_api_key == ""
    assert settings.gemini_api_key == ""


def test_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("YOUTUBE_API_KEY", "abc123")
    settings = Settings.from_env()
    assert settings.log_level == "DEBUG"
    assert settings.youtube_api_key == "abc123"


def test_reads_env_file(tmp_path: Path) -> None:
    env_file = write_env(tmp_path, "LOG_LEVEL=warning\nYOUTUBE_API_KEY=from-file\n")
    settings = Settings.from_env(env_file)
    assert settings.log_level == "WARNING"
    assert settings.youtube_api_key == "from-file"


def test_reads_dot_env_in_current_folder_by_default(tmp_path: Path) -> None:
    write_env(tmp_path, "YOUTUBE_API_KEY=from-default-file\n")
    assert Settings.from_env().youtube_api_key == "from-default-file"


def test_terminal_value_wins_over_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_file = write_env(tmp_path, "YOUTUBE_API_KEY=from-file\n")
    monkeypatch.setenv("YOUTUBE_API_KEY", "from-terminal")
    assert Settings.from_env(env_file).youtube_api_key == "from-terminal"


def test_missing_file_is_fine(tmp_path: Path) -> None:
    assert Settings.from_env(tmp_path / "nope.env").youtube_api_key == ""


def test_env_file_none_skips_the_file(tmp_path: Path) -> None:
    write_env(tmp_path, "YOUTUBE_API_KEY=from-file\n")
    assert Settings.from_env(None).youtube_api_key == ""


def test_comments_quotes_and_blank_lines_are_handled(tmp_path: Path) -> None:
    env_file = write_env(
        tmp_path,
        '# my settings\n\nYOUTUBE_API_KEY="quoted-key"  # inline comment\nLOG_LEVEL=\n',
    )
    settings = Settings.from_env(env_file)
    assert settings.youtube_api_key == "quoted-key"
    assert settings.log_level == "INFO"  # empty value falls back to the default


def test_file_does_not_change_the_process_environment(tmp_path: Path) -> None:
    env_file = write_env(tmp_path, "YOUTUBE_API_KEY=from-file\n")
    Settings.from_env(env_file)
    assert "YOUTUBE_API_KEY" not in os.environ


def test_reads_groq_key_from_file_and_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = write_env(tmp_path, "GROQ_API_KEY=groq-from-file\n")
    assert Settings.from_env(env_file).groq_api_key == "groq-from-file"
    monkeypatch.setenv("GROQ_API_KEY", "groq-from-terminal")
    assert Settings.from_env(env_file).groq_api_key == "groq-from-terminal"


def test_reads_gemini_key_from_file_and_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = write_env(tmp_path, "GEMINI_API_KEY=gemini-from-file\n")
    assert Settings.from_env(env_file).gemini_api_key == "gemini-from-file"
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-from-terminal")
    assert Settings.from_env(env_file).gemini_api_key == "gemini-from-terminal"


def test_reads_database_url_and_hides_it_when_printed(tmp_path: Path) -> None:
    file = tmp_path / "test.env"
    file.write_text("DATABASE_URL=postgresql://u:s3cret@localhost/db\n", encoding="utf-8")
    settings = Settings.from_env(file)
    assert settings.database_url == "postgresql://u:s3cret@localhost/db"
    assert "s3cret" not in repr(settings)
