"""Fetch English or Hindi transcripts for YouTube videos (FR-05, ADR-0001).

This is the only module that imports `youtube-transcript-api`. The library reads
YouTube's web pages rather than the official API, so it can break or be blocked at
any time: keeping it here means a fix touches one file, and every failure becomes a
status instead of an exception. It does not use YouTube Data API quota.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

import requests
from youtube_transcript_api import (
    NoTranscriptFound,
    PoTokenRequired,
    RequestBlocked,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
    YouTubeTranscriptApiException,
)

logger = logging.getLogger(__name__)

# Order matters: English is preferred over Hindi for the same caption type.
SUPPORTED_LANGUAGES = ("en", "hi")

TranscriptStatus = Literal["ok", "no_captions", "blocked", "error"]
CaptionType = Literal["manual", "auto"]


@dataclass(frozen=True)
class Transcript:
    """The Transcript entity in the data model."""

    video_id: str
    language: str  # "en" or "hi"
    caption_type: CaptionType  # auto-captions are less reliable, especially Hindi (R3)
    text: str


@dataclass(frozen=True)
class TranscriptResult:
    """What happened for one video. `transcript` is set only when status is "ok"."""

    video_id: str
    status: TranscriptStatus
    transcript: Transcript | None = None


class TranscriptProvider(Protocol):
    """Anything that can fetch a transcript, so the source can be swapped (e.g. Whisper)."""

    def fetch(self, video_id: str) -> TranscriptResult: ...


# The parts of the library's objects we rely on, so tests can pass simple fakes.
class _Snippet(Protocol):
    @property
    def text(self) -> str: ...


class AvailableTranscript(Protocol):
    @property
    def language_code(self) -> str: ...

    @property
    def is_generated(self) -> bool: ...

    def fetch(self) -> Iterable[_Snippet]: ...


T = TypeVar("T", bound=AvailableTranscript)
ListTranscripts = Callable[[str], Iterable[AvailableTranscript]]


def base_language(code: str) -> str:
    """Return the main language of a code, so regional variants count: en-IN gives en."""
    return code.split("-")[0].lower()


def choose_transcript(available: Iterable[T]) -> T | None:
    """Pick manual English, then manual Hindi, then auto English, then auto Hindi."""
    best: T | None = None
    best_rank: tuple[bool, int] | None = None
    for transcript in available:
        language = base_language(transcript.language_code)
        if language not in SUPPORTED_LANGUAGES:
            continue
        rank = (transcript.is_generated, SUPPORTED_LANGUAGES.index(language))
        if best_rank is None or rank < best_rank:
            best, best_rank = transcript, rank
    return best


class YouTubeTranscriptProvider:
    """TranscriptProvider backed by `youtube-transcript-api`."""

    def __init__(self, list_transcripts: ListTranscripts | None = None) -> None:
        self._list = list_transcripts or YouTubeTranscriptApi().list

    def fetch(self, video_id: str) -> TranscriptResult:
        try:
            available = list(self._list(video_id))
            chosen = choose_transcript(available)
            if chosen is None:
                codes = sorted({t.language_code for t in available}) or ["none"]
                logger.info(
                    "No English or Hindi transcript for %s (available: %s)",
                    video_id,
                    ", ".join(codes),
                )
                return TranscriptResult(video_id, "no_captions")
            text = " ".join(s.text.strip() for s in chosen.fetch() if s.text.strip())
        except (TranscriptsDisabled, NoTranscriptFound):
            logger.info("No transcript for %s: captions are off or missing", video_id)
            return TranscriptResult(video_id, "no_captions")
        except (RequestBlocked, PoTokenRequired) as exc:
            logger.warning(
                "Transcript for %s blocked by YouTube (%s)", video_id, type(exc).__name__
            )
            return TranscriptResult(video_id, "blocked")
        except (YouTubeTranscriptApiException, requests.RequestException) as exc:
            logger.warning("Transcript for %s failed (%s)", video_id, type(exc).__name__)
            return TranscriptResult(video_id, "error")

        if not text:
            logger.info("Transcript for %s is empty", video_id)
            return TranscriptResult(video_id, "no_captions")
        caption_type: CaptionType = "auto" if chosen.is_generated else "manual"
        language = base_language(chosen.language_code)
        return TranscriptResult(video_id, "ok", Transcript(video_id, language, caption_type, text))
