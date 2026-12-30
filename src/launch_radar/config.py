"""Application settings, read from environment variables and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

# Looked up in the folder the program is started from (the project root).
DEFAULT_ENV_FILE = Path(".env")


@dataclass(frozen=True)
class Settings:
    """Immutable settings object, built once at startup."""

    log_level: str = "INFO"
    youtube_api_key: str = ""
    groq_api_key: str = ""
    gemini_api_key: str = ""
    database_url: str = field(default="", repr=False)  # holds a password

    @classmethod
    def from_env(cls, env_file: str | Path | None = DEFAULT_ENV_FILE) -> Settings:
        """Build settings from the environment, falling back to `env_file`.

        Variables set in the terminal win over the file. A missing file is fine (CI has
        none). The file is only read: the process environment is never changed.
        """
        values: dict[str, str | None] = {}
        if env_file is not None and Path(env_file).is_file():
            values.update(dotenv_values(env_file))
        values.update(os.environ)
        return cls(
            log_level=(values.get("LOG_LEVEL") or "INFO").upper(),
            youtube_api_key=values.get("YOUTUBE_API_KEY") or "",
            groq_api_key=values.get("GROQ_API_KEY") or "",
            gemini_api_key=values.get("GEMINI_API_KEY") or "",
            database_url=values.get("DATABASE_URL") or "",
        )
