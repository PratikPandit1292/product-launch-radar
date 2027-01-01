"""Turn a run's transcripts into checked extractions, one per video (M2 step 5).

For each video with an English or Hindi transcript: clean it (FR-08), cut it into pieces
(FR-12), have the LLM fill the form for each piece (FR-13), drop items whose quote is not
in that piece (R5), combine the pieces into one view of the video, and save it.

Since M4 step 2 (ADR-0003) the run comes from PostgreSQL (or from a run file) and results go
to PostgreSQL, which also decides what is already done. Each video is saved there first, then
copied to `data/extractions/<product>/<video_id>.json`, because topics, totals and the report
still read those files. A database error stops the run; finished videos stay saved.

Providers follow ADR-0004: the main one (Gemini) answers until its free limit is used up
or its key is rejected, then the backup (Groq) takes over for the rest of the run. A
server problem moves only that piece to the backup. One failed piece or video never stops
the run (NFR-04). Results hold quotes from YouTube, so rows and files are deleted after 30
days like run files (NFR-07).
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
from typing import Any, Literal, Protocol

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
from launch_radar.groq_client import GroqClient, ReasoningEffort
from launch_radar.llm import (
    AllProvidersDownError,
    ExtractionFailedError,
    ExtractionOutcome,
    Extractor,
    Failover,
    LLMClient,
    LLMError,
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
    reasoning_effort: ReasoningEffort | None = None  # Groq only


MAIN = ProviderChoice("main", "gemini", "gemini-3.5-flash-lite", "low")
BACKUP = ProviderChoice("backup", "groq", "openai/gpt-oss-120b")  # transcripts (M2)
# Comments (M3 step 5): with default thinking, a 50-comment answer was cut off.
COMMENT_BACKUP = ProviderChoice(
    "backup", "groq", "openai/gpt-oss-120b", reasoning_effort="low"
)


def available_providers(
    settings: Settings, choices: Sequence[ProviderChoice] = (MAIN, BACKUP)
) -> list[ProviderChoice]:
    """Main then backup, leaving out any provider whose key is not set."""
    keys = {"gemini": settings.gemini_api_key, "groq": settings.groq_api_key}
    return [choice for choice in choices if keys[choice.provider]]


def make_client(choice: ProviderChoice, settings: Settings) -> LLMClient:
    if choice.provider == "groq":
        return GroqClient(
            settings.groq_api_key, model=choice.model, reasoning_effort=choice.reasoning_effort
        )
    return GeminiClient(
        settings.gemini_api_key, model=choice.model, thinking_level=choice.thinking_level
    )


# --- reading a run -----------------------------------------------------------------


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
    run_path: Path  # may not exist when the run came from the database
    videos: list[VideoSource]
    no_transcript: int = 0
    other_language: int = 0


def run_file_path(record: dict[str, Any], runs_dir: Path = DEFAULT_RUNS_DIR) -> Path:
    """Where the collector writes (or wrote) this run's file, named after its start in UTC.

    The file need not exist. Raises `ValueError` if the record is not a run.
    """
    try:
        product = str(record["summary"]["product"])
        started_at = datetime.fromisoformat(record["summary"]["started_at"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"not a readable run ({type(exc).__name__})") from None
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=UTC)
    stamp = started_at.astimezone(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    return runs_dir / slugify(product) / f"{stamp}.json"


def read_run_file(path: Path) -> Any:
    """The parsed JSON of a run file. Raises `ValueError` if it cannot be read."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"not a readable run file: {path} ({type(exc).__name__})") from None


def run_parts(record: Any, run_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """A run's product and its video records. Raises `ValueError` if the record is not a run."""
    try:
        return str(record["summary"]["product"]), list(record["videos"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"not a readable run file: {run_path} ({type(exc).__name__})") from None


def load_run_videos(path: Path) -> RunVideos:
    """`run_videos_from_record` for a run file. Raises `ValueError` if it is not readable."""
    return run_videos_from_record(read_run_file(path), path)


def run_videos_from_record(record: dict[str, Any], run_path: Path) -> RunVideos:
    """The videos of one run that have an English or Hindi transcript, in run order.

    `record` has the run file's shape (`Store.load_run` returns it too). Raises `ValueError`
    if it is not a run.
    """
    product, records = run_parts(record, run_path)
    videos: list[VideoSource] = []
    no_transcript = other_language = 0
    for video in records:
        transcript = (video.get("transcript") or {}).get("transcript")
        text = clean_text(str((transcript or {}).get("text") or ""))
        if not transcript or not text:
            no_transcript += 1
            continue
        if transcript.get("language") not in LANGUAGES:
            other_language += 1
            continue
        details = video["details"]
        videos.append(
            VideoSource(
                video_id=str(details["video_id"]),
                title=str(details.get("title") or ""),
                language=str(transcript["language"]),
                caption_type=str(transcript.get("caption_type") or ""),
                text=text,
            )
        )
    return RunVideos(product, run_path, videos, no_transcript, other_language)


# --- main provider first, backup second --------------------------------------------


class FailoverExtractor:
    """Transcript pieces through `llm.Failover` (ADR-0004): see there for the rules."""

    def __init__(self, extractors: Sequence[tuple[str, Extractor]]) -> None:
        self._failover = Failover(extractors)

    def extract(
        self, source_id: str, text: str, *, product: str, title: str, part: int, parts: int
    ) -> ExtractionOutcome:
        return self._failover.call(
            source_id,
            lambda extractor: extractor.extract(
                source_id, text, product=product, title=title, part=part, parts=parts
            ),
        )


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


# --- the saved record and its JSON copy --------------------------------------------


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


class ExtractionStore(Protocol):
    """The part of `db.store.Store` an extract run uses."""

    def load_extractions(self, product: str) -> list[dict[str, Any]]: ...

    def save_video_extraction(self, record: dict[str, Any]) -> None: ...

    def purge(self, now: datetime) -> dict[str, int]: ...


def finished_videos(extractions: Iterable[dict[str, Any]]) -> set[str]:
    """IDs of the videos fully extracted with the current prompt version."""
    return {
        str(record["video_id"])
        for record in extractions
        if record["source_type"] == "video"
        and record["status"] == "ok"
        and record["prompt_version"] == prompts.PROMPT_VERSION
    }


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
        store: ExtractionStore,
        out_dir: Path = DEFAULT_EXTRACTIONS_DIR,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        timer: Callable[[], float] = time.monotonic,
        progress: Callable[[str], None] = lambda line: None,
    ) -> None:
        self._failover = FailoverExtractor(extractors)
        self._store = store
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
        now = self._clock()
        counts["files_purged"] = purge_old_extractions(self._out_dir, now)
        counts["db_rows_purged"] = sum(self._store.purge(now).values())
        done = (
            set() if redo else finished_videos(self._store.load_extractions(run_videos.product))
        )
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
            if stopped:
                counts["videos_not_done"] += 1
                continue
            if source.video_id in done:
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
            self._store.save_video_extraction(record)
            write_json(folder / f"{source.video_id}.json", record)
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
    settings: Settings, progress: Callable[[str], None], store: ExtractionStore
) -> ExtractionRunner:
    extractors = [
        (choice.provider, Extractor(make_client(choice, settings)))
        for choice in available_providers(settings)
    ]
    return ExtractionRunner(extractors, store=store, progress=progress)
