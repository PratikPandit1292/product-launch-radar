import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, cast

import pytest
import requests
from youtube_transcript_api import (
    AgeRestricted,
    InvalidVideoId,
    IpBlocked,
    NoTranscriptFound,
    PoTokenRequired,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeDataUnparsable,
)

from launch_radar.transcripts import (
    Transcript,
    TranscriptProvider,
    TranscriptResult,
    TranscriptStatus,
    YouTubeTranscriptProvider,
    base_language,
    choose_transcript,
)


@dataclass(frozen=True)
class FakeSnippet:
    text: str


@dataclass
class FakeTranscript:
    """Stands in for the library's Transcript: a language, a type, and its text."""

    language_code: str
    is_generated: bool
    lines: list[str] = field(default_factory=lambda: ["hello", "world"])

    def fetch(self) -> list[FakeSnippet]:
        return [FakeSnippet(line) for line in self.lines]


def manual(code: str, *lines: str) -> FakeTranscript:
    return FakeTranscript(code, False, list(lines) or ["hello", "world"])


def auto(code: str, *lines: str) -> FakeTranscript:
    return FakeTranscript(code, True, list(lines) or ["hello", "world"])


def provider(*available: FakeTranscript) -> YouTubeTranscriptProvider:
    return YouTubeTranscriptProvider(lambda _video_id: list(available))


def failing(exc: Exception) -> YouTubeTranscriptProvider:
    def list_transcripts(_video_id: str) -> Iterable[FakeTranscript]:
        raise exc

    return YouTubeTranscriptProvider(list_transcripts)


# --- choosing a track ------------------------------------------------------


@pytest.mark.parametrize(
    ("available", "expected"),
    [
        ([auto("en"), manual("en")], ("en", False)),  # manual beats auto
        ([auto("en"), manual("hi")], ("hi", False)),  # manual Hindi beats auto English
        ([manual("hi"), manual("en")], ("en", False)),  # English first for the same type
        ([auto("hi"), auto("en")], ("en", True)),  # auto English when there is no manual
        ([auto("hi"), manual("fr")], ("hi", True)),  # auto Hindi is the last resort
        ([manual("en-IN")], ("en-IN", False)),  # regional English counts as English
    ],
)
def test_choose_transcript_priority(
    available: list[FakeTranscript], expected: tuple[str, bool]
) -> None:
    chosen = choose_transcript(available)
    assert chosen is not None
    assert (chosen.language_code, chosen.is_generated) == expected


def test_choose_transcript_ignores_other_languages() -> None:
    assert choose_transcript([manual("fr"), auto("ta")]) is None
    assert choose_transcript([]) is None


@pytest.mark.parametrize(
    ("code", "expected"), [("en", "en"), ("en-IN", "en"), ("EN-us", "en"), ("hi", "hi")]
)
def test_base_language(code: str, expected: str) -> None:
    assert base_language(code) == expected


# --- fetching --------------------------------------------------------------


def test_fetch_maps_language_type_and_joined_text() -> None:
    result = provider(auto("en"), manual("hi-IN", " namaste ", "", "duniya")).fetch("vid")
    assert result == TranscriptResult(
        "vid", "ok", Transcript("vid", "hi", "manual", "namaste duniya")
    )


def test_fetch_auto_captions_are_marked_auto() -> None:
    result = provider(auto("en-US", "great camera")).fetch("vid")
    assert result.transcript is not None
    assert (result.transcript.language, result.transcript.caption_type) == ("en", "auto")


def test_fetch_other_languages_only_gives_no_captions_and_logs_them(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="launch_radar.transcripts"):
        result = provider(manual("fr"), auto("ta")).fetch("vid")
    assert result == TranscriptResult("vid", "no_captions")
    assert "available: fr, ta" in caplog.text


def test_fetch_no_tracks_at_all_gives_no_captions() -> None:
    assert provider().fetch("vid").status == "no_captions"


def test_fetch_empty_text_gives_no_captions() -> None:
    assert provider(manual("en", " ", "")).fetch("vid").status == "no_captions"


ERRORS: list[tuple[str, Callable[[], Exception], TranscriptStatus]] = [
    ("disabled", lambda: TranscriptsDisabled("vid"), "no_captions"),
    ("not-found", lambda: NoTranscriptFound("vid", ["en"], cast(Any, [])), "no_captions"),
    ("blocked", lambda: RequestBlocked("vid"), "blocked"),
    ("ip-blocked", lambda: IpBlocked("vid"), "blocked"),
    ("po-token", lambda: PoTokenRequired("vid"), "blocked"),
    ("unavailable", lambda: VideoUnavailable("vid"), "error"),
    ("unplayable", lambda: VideoUnplayable("vid", None, []), "error"),
    ("age-restricted", lambda: AgeRestricted("vid"), "error"),
    ("invalid-id", lambda: InvalidVideoId("vid"), "error"),
    ("unparsable", lambda: YouTubeDataUnparsable("vid"), "error"),
    ("network", lambda: requests.ConnectionError("offline"), "error"),
]


@pytest.mark.parametrize(
    ("make_error", "status"), [e[1:] for e in ERRORS], ids=[e[0] for e in ERRORS]
)
def test_fetch_turns_errors_into_statuses(
    make_error: Callable[[], Exception], status: TranscriptStatus
) -> None:
    assert failing(make_error()).fetch("vid") == TranscriptResult("vid", status)


def test_error_while_downloading_the_chosen_track_is_handled() -> None:
    class BrokenTranscript(FakeTranscript):
        def fetch(self) -> list[FakeSnippet]:
            raise RequestBlocked("vid")

    assert provider(BrokenTranscript("en", False)).fetch("vid").status == "blocked"


def test_blocked_is_logged_as_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="launch_radar.transcripts"):
        failing(IpBlocked("vid")).fetch("vid")
    assert "Transcript for vid blocked by YouTube (IpBlocked)" in caplog.text


def test_provider_satisfies_the_interface() -> None:
    chosen: TranscriptProvider = provider(manual("en"))
    assert chosen.fetch("vid").status == "ok"


# --- real network check, run by hand with: pytest -m smoke ----------------

# "Me at the zoo", the first YouTube video: public and has English captions.
SMOKE_VIDEO_ID = "jNQXAC9IVRw"


@pytest.mark.smoke
def test_smoke_real_youtube_transcript() -> None:
    result = YouTubeTranscriptProvider().fetch(SMOKE_VIDEO_ID)
    if result.status == "blocked":
        pytest.skip("YouTube is blocking transcript requests from this network")
    assert result.status == "ok"
    assert result.transcript is not None
    assert result.transcript.language == "en"
    assert result.transcript.text
