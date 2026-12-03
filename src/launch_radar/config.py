"""Application settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Immutable settings object, built once at startup."""

    log_level: str = "INFO"
    youtube_api_key: str = ""

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
            youtube_api_key=os.environ.get("YOUTUBE_API_KEY", ""),
        )

    