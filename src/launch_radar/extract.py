"""M2 step 5: turn a run file's transcripts into checked extractions, one file per video.

For each video with an English or Hindi transcript: clean it (FR-08), cut it into pieces
(FR-12), have the LLM fill the form for each piece (FR-13), drop items whose quote is not
in that piece (R5), combine the pieces into one view of the video, and save it to
`data/extractions/<product>/<video_id>.json`.

Providers follow ADR-0004: the main one (Gemini) answers until its free limit is used up
or its key is rejected, then the backup (Groq) takes over for the rest of the run. A
server problem moves only that piece to the backup. One failed piece or video never stops
the run (NFR-04). Saved files hold quotes from YouTube, so they are deleted after 30 days
like run files (NFR-07).
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from launch_radar import prompts
from launch_radar.cache import RETENTION_DAYS
from launch_radar.collector import DEFAULT_RUNS_DIR, slugify
from launch_radar.config import Settings
from launch_radar.extraction import (
    Aspect,
    Claim,
    RedFlag,
    Sentiment,
    VideoExtraction,
    check_evidence,
    normalize,
)
from launch_radar.gemini_client import GeminiClient, ThinkingLevel
from launch_radar.groq_client import GroqClient
from launch_radar.llm import (
    ExtractionFailedError,
    ExtractionOutcome,
    Extractor,
    LLMClient,
    LLMError,
    ProviderAuthError,
    ProviderExhaustedError,
    ProviderUnavailableError,
)
from launch_radar.preprocess import chunk_text, clean_text

logger = logging.getLogger(__name__)

DEFAULT_EXTRACTIONS_DIR = Path("data/extractions")
EXTRACTION_SCHEMA_VERSION = 1
LANGUAGES = ("en", "hi")  # FR-09: only English and Hindi are analysed

VideoStatus = Literal["ok", "partial", "failed"]


# --- which providers (ADR-0004) ----------------------------------------------------


@dataclass(frozen=True)
class ProviderChoice:
    role: Literal["main", "backup"]
    provider: Literal["gemini", "groq"]
    model: str
    thinking_level: ThinkingLevel | None = None


MAIN = ProviderChoice("main", "gemini", "gemini-3.5-flash-lite", "low")
BACKUP = ProviderChoice("backup", "groq", "openai/gpt-oss-120b")


def available_providers(settings: Settings) -> list[ProviderChoice]:
    """Main then backup, leaving out any provider whose key is not set."""
    keys = {"gemini": settings.gemini_api_key, "groq": settings.groq_api_key}
    return [choice for choice in (MAIN, BACKUP) if keys[choice.provider]]


def make_client(choice: ProviderChoice, settings: Settings) -> LLMClient:
    if choice.provider == "groq":
        return GroqClient(settings.groq_api_key, model=choice.model)
    return GeminiClient(
        settings.gemini_api_key, model=choice.model, thinking_level=choice.thinking_level
    )


# --- reading a run file ------------------------------------------------------------


@dataclass(frozen=True)
class VideoSource:
    video_id: str
    title: str
    language: str
    caption_type: str
    text: str  # the whole transcript, cleaned


@dataclass(frozen=True)
class RunVideos:
    product: str
    run_path: Path
    videos: list[VideoSource]
    no_transcript: int = 0
    other_language: int = 0


def find_latest_run(product: str, runs_dir: Path = DEFAULT_RUNS_DIR) -> Path | None:
    """The newest run file for a product (file names are UTC times), or None."""
    files = sorted((runs_dir / slugify(product)).glob("*.json"))
    return files[-1] if files else None


def load_run_videos(path: Path) -> RunVideos:
    """The videos of one run file that have an English or Hindi transcript, in run order.

    Raises `ValueError` if the file is not a readable run file.
    """
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
        product = str(run["summary"]["product"])
        records = list(run["videos"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"not a readable run file: {path} ({type(exc).__name__})") from None
    videos: list[VideoSource] = []
    no_transcript = other_language = 0
    for record in records:
        transcript = (record.get("transcript") or {}).get("transcript")
        text = clean_text(str((transcript or {}).get("text") or ""))
        if not transcript or not text:
            no_transcript += 1
            continue
        if transcript.get("language") not in LANGUAGES:
            other_language += 1
            continue
        details = record["details"]
        videos.append(
            VideoSource(
                video_id=str(details["video_id"]),
                title=str(details.get("title") or ""),
                language=str(transcript["language"]),
                caption_type=str(transcript.get("caption_type") or ""),
                text=text,
            )
        )
    return RunVideos(product, path, videos, no_transcript, other_language)


# --- main provider first, backup second --------------------------------------------


class AllProvidersDownError(LLMError):
    """Every provider is used up or has a rejected key: nothing more can be done this run."""


class FailoverExtractor:
    """Tries the providers in order (ADR-0004).

    - Free limit used up, or key rejected: that provider is not used again this run.
    - Server problem (after its own retries): only this piece moves to the next provider.
    - Answer never fits the form, or the request is refused: the piece fails (no failover).
    """

    def __init__(self, extractors: Sequence[tuple[str, Extractor]]) -> None:
        if not extractors:
            raise ValueError("at least one provider is needed")
        self._extractors = list(extractors)
        self._down: dict[str, str] = {}

    def extract(
        self, source_id: str, text: str, *, product: str, title: str, part: int, parts: int
    ) -> ExtractionOutcome:
        unavailable: ProviderUnavailableError | None = None
        for name, extractor in self._extractors:
            if name in self._down:
                continue
            try:
                return extractor.extract(
                    source_id, text, product=product, title=title, part=part, parts=parts
                )
            except (ProviderExhaustedError, ProviderAuthError) as exc:
                self._down[name] = str(exc)
                logger.warning("%s; not using %s again in this run", exc, name)
            except ProviderUnavailableError as exc:
                unavailable = exc
                logger.warning("%s: %s; trying the next provider for this piece", source_id, exc)
        if len(self._down) == len(self._extractors):
            raise AllProvidersDownError("; ".join(self._down.values()))
        assert unavailable is not None  # every provider was either down or unavailable
        raise unavailable


# --- combining pieces --------------------------------------------------------------


@dataclass(frozen=True)
class PieceOutcome:
    part: int
    status: Literal["ok", "failed"]
    model: str = ""
    error: str = ""
    attempts: int = 0
    checked: int = 0
    verified: int = 0
    result: VideoExtraction | None = None  # after the fact-check: fake items removed


@dataclass(frozen=True)
class CombinedView:
    overall_sentiment: Sentiment | None
    aspects: list[Aspect] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    red_flags: list[RedFlag] = field(default_factory=list)


def overall_verdict(verdicts: Sequence[Sentiment]) -> Sentiment | None:
    """The most common verdict across pieces; on a tie, the latest piece's (the reviewer's
    verdict usually comes at the end)."""
    if not verdicts:
        return None
    counts = Counter(verdicts)
    top = max(counts.values())
    return next(v for v in reversed(verdicts) if counts[v] == top)


def combine(results: Sequence[VideoExtraction]) -> CombinedView:
    """One view of a video from its pieces, in piece order.

    Pieces overlap a little, so the same finding can come back twice: an aspect is kept once
    per (name, sentiment), so a change of opinion during the video survives; claims and red
    flags are kept once per text.
    """
    aspects: dict[tuple[str, str], Aspect] = {}
    claims: dict[str, Claim] = {}
    red_flags: dict[tuple[str, str], RedFlag] = {}
    for result in results:
        for aspect in result.aspects:
            aspects.setdefault((aspect.name, aspect.sentiment), aspect)
        for claim in result.claims:
            claims.setdefault(normalize(claim.text), claim)
        for flag in result.red_flags:
            red_flags.setdefault((flag.type, normalize(flag.description)), flag)
    return CombinedView(
        overall_verdict([r.overall_sentiment for r in results]),
        list(aspects.values()),
        list(claims.values()),
        list(red_flags.values()),
    )


def video_status(pieces: Sequence[PieceOutcome]) -> VideoStatus:
    ok = sum(p.status == "ok" for p in pieces)
    if ok == len(pieces) and pieces:
        return "ok"
    return "partial" if ok else "failed"


# --- the saved file ----------------------------------------------------------------


def video_record(
    source: VideoSource,
    product: str,
    run_path: Path,
    pieces: Sequence[PieceOutcome],
    created_at: datetime,
) -> dict[str, Any]:
    results = [p.result for p in pieces if p.result is not None]
    combined = combine(results)
    return {
        "schema": EXTRACTION_SCHEMA_VERSION,
        "source_type": "video",
        "video_id": source.video_id,
        "product": product,
        "title": source.title,
        "language": source.language,
        "caption_type": source.caption_type,
        "run_file": run_path.as_posix(),
        "prompt_version": prompts.PROMPT_VERSION,
        "created_at": created_at.isoformat(),
        "status": video_status(pieces),
        "combined": {
            "overall_sentiment": combined.overall_sentiment,
            "aspects": [a.model_dump() for a in combined.aspects],
            "claims": [c.model_dump() for c in combined.claims],
            "red_flags": [r.model_dump() for r in combined.red_flags],
        },
        "pieces": [
            {
                "part": p.part,
                "status": p.status,
                "model": p.model,
                "error": p.error,
                "attempts": p.attempts,
                "quotes_checked": p.checked,
                "quotes_real": p.verified,
                "result": None if p.result is None else p.result.model_dump(),
            }
            for p in pieces
        ],
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write the whole file or nothing: an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def already_done(path: Path) -> bool:
    """True if this video was fully extracted with the current prompt version."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return bool(
            record["status"] == "ok" and record["prompt_version"] == prompts.PROMPT_VERSION
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def purge_old_extractions(
    out_dir: Path, now: datetime, days: int = RETENTION_DAYS
) -> int:
    """Delete extraction files created more than `days` ago (NFR-07). Returns how many."""
    if not out_dir.is_dir():
        return 0
    cutoff = now - timedelta(days=days)
    deleted = 0
    for path in out_dir.glob("*/*.json*"):
        try:
            if path.suffix == ".tmp":
                raise ValueError("leftover from an interrupted write")
            record = json.loads(path.read_text(encoding="utf-8"))
            expired = datetime.fromisoformat(record["created_at"]) < cutoff
        except (OSError, ValueError, KeyError, TypeError):
            expired = True  # unusable, and may still hold YouTube text
        if expired:
            path.unlink()
            deleted += 1
    return deleted


# --- one extract run ---------------------------------------------------------------


@dataclass(frozen=True)
class ExtractSummary:
    product: str
    run_path: Path
    out_dir: Path
    counts: dict[str, int]
    pieces_by_model: dict[str, int]
    failed: list[str]  # "video_id part n: reason"
    stopped: str  # why the run stopped early ("" if it did not)
    seconds: float


class ExtractionRunner:
    def __init__(
        self,
        extractors: Sequence[tuple[str, Extractor]],
        *,
        out_dir: Path = DEFAULT_EXTRACTIONS_DIR,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        timer: Callable[[], float] = time.monotonic,
        progress: Callable[[str], None] = lambda line: None,
    ) -> None:
        self._failover = FailoverExtractor(extractors)
        self._out_dir = out_dir
        self._clock = clock
        self._timer = timer
        self._progress = progress

    def run(
        self,
        run_videos: RunVideos,
        *,
        limit: int | None = None,
        video_ids: Iterable[str] = (),
        redo: bool = False,
    ) -> ExtractSummary:
        began = self._timer()
        counts: Counter[str] = Counter(
            no_transcript=run_videos.no_transcript, other_language=run_videos.other_language
        )
        counts["files_purged"] = purge_old_extractions(self._out_dir, self._clock())
        folder = self._out_dir / slugify(run_videos.product)
        by_model: Counter[str] = Counter()
        failed: list[str] = []
        stopped = ""

        chosen = run_videos.videos
        wanted = list(dict.fromkeys(video_ids))
        if wanted:
            known = {v.video_id for v in chosen}
            counts["not_in_run_file"] = sum(v not in known for v in wanted)
            chosen = [v for v in chosen if v.video_id in wanted]
        if limit is not None:
            chosen = chosen[:limit]

        for number, source in enumerate(chosen, start=1):
            label = f"[{number}/{len(chosen)}] {source.language} {source.video_id}"
            path = folder / f"{source.video_id}.json"
            if stopped:
                counts["videos_not_done"] += 1
                continue
            if not redo and already_done(path):
                counts["videos_already_done"] += 1
                self._progress(f"{label}: already done")
                continue
            pieces, stopped = self._extract_video(run_videos.product, source, failed)
            if not any(p.status == "ok" for p in pieces) and stopped:
                counts["videos_not_done"] += 1  # nothing to save; the next run tries again
                self._progress(f"{label}: not done ({stopped})")
                continue
            record = video_record(
                source, run_videos.product, run_videos.run_path, pieces, self._clock()
            )
            write_json(path, record)
            status = video_status(pieces)
            counts[f"videos_{status}"] += 1
            for p in pieces:
                counts[f"pieces_{p.status}"] += 1
                counts["quotes_checked"] += p.checked
                counts["quotes_real"] += p.verified
                if p.status == "ok":
                    by_model[p.model] += 1
            models = ", ".join(sorted({p.model for p in pieces if p.model})) or "none"
            real = sum(p.verified for p in pieces)
            checked = sum(p.checked for p in pieces)
            self._progress(
                f"{label}: {status}, {sum(p.status == 'ok' for p in pieces)}/{len(pieces)} "
                f"pieces, {real}/{checked} quotes real ({models})"
            )

        return ExtractSummary(
            product=run_videos.product,
            run_path=run_videos.run_path,
            out_dir=folder,
            counts=dict(counts),
            pieces_by_model=dict(by_model),
            failed=failed,
            stopped=stopped,
            seconds=round(self._timer() - began, 1),
        )

    def _extract_video(
        self, product: str, source: VideoSource, failed: list[str]
    ) -> tuple[list[PieceOutcome], str]:
        chunks = chunk_text(source.text)
        pieces: list[PieceOutcome] = []
        stopped = ""
        for chunk in chunks:
            part = chunk.index + 1
            if stopped:
                pieces.append(PieceOutcome(part, "failed", error=f"not done: {stopped}"))
                continue
            try:
                outcome = self._failover.extract(
                    source.video_id,
                    chunk.text,
                    product=product,
                    title=source.title,
                    part=part,
                    parts=len(chunks),
                )
            except AllProvidersDownError as exc:
                stopped = str(exc)
                pieces.append(PieceOutcome(part, "failed", error=f"not done: {stopped}"))
                continue
            except LLMError as exc:
                attempts = exc.attempts if isinstance(exc, ExtractionFailedError) else 0
                pieces.append(PieceOutcome(part, "failed", error=str(exc), attempts=attempts))
                failed.append(f"{source.video_id} part {part}: {exc}")
                logger.warning("%s part %d failed: %s", source.video_id, part, exc)
                continue
            report = check_evidence(outcome.extraction.result, chunk.text)
            pieces.append(
                PieceOutcome(
                    part,
                    "ok",
                    model=outcome.extraction.model,
                    attempts=outcome.attempts,
                    checked=report.checked,
                    verified=report.verified,
                    result=report.extraction,
                )
            )
        return pieces, stopped


def default_runner(
    settings: Settings, progress: Callable[[str], None]
) -> ExtractionRunner:
    extractors = [
        (choice.provider, Extractor(make_client(choice, settings)))
        for choice in available_providers(settings)
    ]
    return ExtractionRunner(extractors, progress=progress)
