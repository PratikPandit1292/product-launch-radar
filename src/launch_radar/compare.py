"""Compare LLM candidates on the same transcript pieces (M2 step 4, ADR-0004).

Run by hand (it spends free LLM calls):
    python -m launch_radar.compare
    python -m launch_radar.compare --candidates gemini-lite-v2,groq-120b-v2 --per-language 1

Every candidate (provider + model + prompt version + thinking setting) gets the same
sample: piece 1 of 5 English and 5 Hindi videos from the run files, spread across products.
It uses the normal `Extractor`, so the usual pacing, backoff and re-ask rules apply, and it
checks every quote with `check_evidence`.

Three files are written to data/eval/compare-<UTC time>/:
- summary.md: numbers only (no quotes or titles), safe to copy into docs/.
- side_by_side.md: every candidate's answer per piece, for a human check.
- results.json: everything.
data/ is gitignored, and folders older than 30 days are deleted (NFR-07: they hold
YouTube text).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from itertools import combinations, zip_longest
from pathlib import Path
from typing import Any, Literal

from launch_radar.config import Settings
from launch_radar.extraction import VideoExtraction, check_evidence, quote_in_source
from launch_radar.gemini_client import GeminiClient, ThinkingLevel
from launch_radar.groq_client import GroqClient
from launch_radar.llm import (
    ExtractionFailedError,
    Extractor,
    LLMClient,
    LLMError,
    LLMReply,
    ProviderExhaustedError,
    ProviderUnavailableError,
    RateLimitedError,
    Turn,
)
from launch_radar.preprocess import chunk_text, clean_text

DEFAULT_RUNS_DIR = Path("data/runs")
DEFAULT_EVAL_DIR = Path("data/eval")
PER_LANGUAGE = 5
MIN_WORDS = 300  # shorter transcripts say too little to compare on
KEEP_DAYS = 30
LANGUAGES = ("en", "hi")
FOLDER_PREFIX = "compare-"
FOLDER_TIME_FORMAT = "%Y%m%dT%H%M%SZ"

# Pass/fail gates, written down before any results existed (step 4 plan).
GATE_MIN_OK_SHARE = 0.9  # a valid form for at least 9 of 10 pieces
GATE_MAX_FAKE_RATIO = 0.15

Provider = Literal["groq", "gemini"]


@dataclass(frozen=True)
class Candidate:
    """One contestant: one thing changes at a time between candidates."""

    name: str
    provider: Provider
    model: str
    prompt_version: str
    thinking_level: ThinkingLevel | None = None


CANDIDATES: tuple[Candidate, ...] = (
    Candidate("groq-120b-v1", "groq", "openai/gpt-oss-120b", "v1"),
    Candidate("groq-120b-v2", "groq", "openai/gpt-oss-120b", "v2"),
    Candidate("gemini-lite-v1", "gemini", "gemini-3.5-flash-lite", "v1"),
    Candidate("gemini-lite-v2", "gemini", "gemini-3.5-flash-lite", "v2"),
    Candidate("gemini-lite-v2-low", "gemini", "gemini-3.5-flash-lite", "v2", "low"),
    Candidate("groq-20b-v2", "groq", "openai/gpt-oss-20b", "v2"),
)


# --- the sample --------------------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    """Piece 1 of one video's cleaned transcript."""

    video_id: str
    product: str
    language: str
    caption_type: str
    title: str
    views: int
    words: int  # in the whole cleaned transcript
    parts: int  # how many pieces the whole transcript has
    text: str  # piece 1


def load_samples(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    per_language: int = PER_LANGUAGE,
    min_words: int = MIN_WORDS,
) -> list[Sample]:
    """The same sample every time for the same run files: English first, then Hindi.

    Within a language, products take turns (so every product is represented) and each
    product's videos are taken most-viewed first. A video in several run files is used once,
    from the newest file.
    """
    by_video: dict[str, Sample] = {}
    for path in sorted(runs_dir.glob("*/*.json")):  # file names are UTC times: oldest first
        run = json.loads(path.read_text(encoding="utf-8"))
        product = str(run.get("summary", {}).get("product") or path.parent.name)
        for video in run.get("videos", []):
            transcript = (video.get("transcript") or {}).get("transcript")
            if not transcript or transcript.get("language") not in LANGUAGES:
                continue
            cleaned = clean_text(str(transcript.get("text") or ""))
            words = len(cleaned.split())
            if words <= min_words:
                continue
            pieces = chunk_text(cleaned)
            details = video["details"]
            by_video[details["video_id"]] = Sample(
                video_id=details["video_id"],
                product=product,
                language=transcript["language"],
                caption_type=str(transcript.get("caption_type") or ""),
                title=str(details.get("title") or ""),
                views=int(details.get("views") or 0),
                words=words,
                parts=len(pieces),
                text=pieces[0].text,
            )

    chosen: list[Sample] = []
    for language in LANGUAGES:
        per_product: dict[str, list[Sample]] = {}
        for sample in by_video.values():
            if sample.language == language:
                per_product.setdefault(sample.product, []).append(sample)
        queues = [
            sorted(videos, key=lambda s: (-s.views, s.video_id))
            for _, videos in sorted(per_product.items())
        ]
        turns = [s for row in zip_longest(*queues) for s in row if s is not None]
        chosen.extend(turns[:per_language])
    return chosen


# --- running a candidate -----------------------------------------------------------


class CountingClient:
    """Wraps a client to count "slow down" answers and server problems, changing nothing."""

    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self.rate_limited = 0
        self.server_errors = 0

    @property
    def provider(self) -> str:
        return self._inner.provider

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def min_interval_s(self) -> float:
        return self._inner.min_interval_s

    def complete(self, system: str, turns: list[Turn], schema: dict[str, Any]) -> LLMReply:
        try:
            return self._inner.complete(system, turns, schema)
        except RateLimitedError:
            self.rate_limited += 1
            raise
        except ProviderUnavailableError:
            self.server_errors += 1
            raise


PieceStatus = Literal["ok", "failed", "skipped"]


@dataclass(frozen=True)
class PieceResult:
    video_id: str
    language: str
    status: PieceStatus
    error: str = ""
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    result: VideoExtraction | None = None
    checked: int = 0
    verified: int = 0
    dropped: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateRun:
    candidate: Candidate
    pieces: tuple[PieceResult, ...]
    wall_seconds: float
    rate_limited: int
    server_errors: int


def run_candidate(
    candidate: Candidate,
    client: LLMClient,
    samples: Sequence[Sample],
    *,
    sleep: Callable[[float], None] = time.sleep,
    timer: Callable[[], float] = time.monotonic,
    progress: Callable[[str], None] = lambda line: None,
) -> CandidateRun:
    """Run one candidate on every sample. One failed piece never stops the rest (NFR-04);
    once the provider's daily limit is used up, the remaining pieces are skipped."""
    counting = CountingClient(client)
    extractor = Extractor(
        counting, prompt_version=candidate.prompt_version, sleep=sleep, timer=timer
    )
    began = timer()
    pieces: list[PieceResult] = []
    exhausted = ""
    for number, sample in enumerate(samples, start=1):
        label = f"{candidate.name} [{number}/{len(samples)}] {sample.language} {sample.video_id}"
        if exhausted:
            pieces.append(PieceResult(sample.video_id, sample.language, "skipped", exhausted))
            progress(f"{label}: skipped (limit used up)")
            continue
        try:
            outcome = extractor.extract(
                sample.video_id,
                sample.text,
                product=sample.product,
                title=sample.title,
                part=1,
                parts=sample.parts,
            )
        except ProviderExhaustedError as exc:
            exhausted = str(exc)
            pieces.append(PieceResult(sample.video_id, sample.language, "skipped", exhausted))
            progress(f"{label}: skipped ({exc})")
            continue
        except ExtractionFailedError as exc:
            pieces.append(
                PieceResult(
                    sample.video_id, sample.language, "failed", str(exc), attempts=exc.attempts
                )
            )
            progress(f"{label}: failed (form still wrong after {exc.attempts} tries)")
            continue
        except LLMError as exc:
            pieces.append(PieceResult(sample.video_id, sample.language, "failed", str(exc)))
            progress(f"{label}: failed ({exc})")
            continue
        result = outcome.extraction.result
        report = check_evidence(result, sample.text)
        pieces.append(
            PieceResult(
                video_id=sample.video_id,
                language=sample.language,
                status="ok",
                attempts=outcome.attempts,
                input_tokens=outcome.input_tokens,
                output_tokens=outcome.output_tokens,
                seconds=round(outcome.seconds, 3),
                result=result,
                checked=report.checked,
                verified=report.verified,
                dropped=tuple(report.dropped),
            )
        )
        progress(
            f"{label}: ok in {outcome.attempts} tr{'y' if outcome.attempts == 1 else 'ies'}, "
            f"{report.verified}/{report.checked} quotes real"
        )
    return CandidateRun(
        candidate=candidate,
        pieces=tuple(pieces),
        wall_seconds=round(timer() - began, 1),
        rate_limited=counting.rate_limited,
        server_errors=counting.server_errors,
    )


# --- the numbers -------------------------------------------------------------------


@dataclass(frozen=True)
class Summary:
    """Scores for one candidate over some pieces (all, or one language)."""

    pieces: int
    ok: int
    failed: int
    skipped: int
    first_try: int
    avg_attempts: float
    fake_ratio: float
    avg_aspects: float
    avg_claims: float
    avg_red_flags: float
    avg_input_tokens: float
    avg_output_tokens: float
    avg_seconds: float


def _avg(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def summarize(pieces: Iterable[PieceResult]) -> Summary:
    """Averages are over the pieces with a valid form; the fake ratio over all their quotes."""
    pieces = list(pieces)
    ok = [p for p in pieces if p.status == "ok" and p.result is not None]
    checked = sum(p.checked for p in ok)
    verified = sum(p.verified for p in ok)
    return Summary(
        pieces=len(pieces),
        ok=len(ok),
        failed=sum(p.status == "failed" for p in pieces),
        skipped=sum(p.status == "skipped" for p in pieces),
        first_try=sum(p.attempts == 1 for p in ok),
        avg_attempts=_avg([p.attempts for p in ok]),
        fake_ratio=round((checked - verified) / checked, 3) if checked else 0.0,
        avg_aspects=_avg([len(p.result.aspects) for p in ok if p.result]),
        avg_claims=_avg([len(p.result.claims) for p in ok if p.result]),
        avg_red_flags=_avg([len(p.result.red_flags) for p in ok if p.result]),
        avg_input_tokens=_avg([p.input_tokens for p in ok]),
        avg_output_tokens=_avg([p.output_tokens for p in ok]),
        avg_seconds=_avg([p.seconds for p in ok]),
    )


def gate_failures(run: CandidateRun) -> list[str]:
    """Why a candidate fails the pass/fail gates (empty list = it passes)."""
    summary = summarize(run.pieces)
    problems = []
    if summary.pieces and summary.ok / summary.pieces < GATE_MIN_OK_SHARE:
        problems.append(f"valid form on only {summary.ok} of {summary.pieces} pieces")
    if summary.fake_ratio > GATE_MAX_FAKE_RATIO:
        problems.append(f"fake-quote ratio {summary.fake_ratio:.0%} is over 15%")
    if summary.skipped:
        problems.append(f"daily limit ran out ({summary.skipped} pieces skipped)")
    return problems


@dataclass(frozen=True)
class Agreement:
    """How often two candidates agree, over pieces where both gave a valid form."""

    shared: int
    same_overall: float
    topic_overlap: float  # average Jaccard overlap of aspect names (a rough signal)


def agreement(a: CandidateRun, b: CandidateRun) -> Agreement:
    results_b = {p.video_id: p.result for p in b.pieces if p.result is not None}
    same: list[float] = []
    overlap: list[float] = []
    for piece in a.pieces:
        other = results_b.get(piece.video_id)
        if piece.result is None or other is None:
            continue
        same.append(1.0 if piece.result.overall_sentiment == other.overall_sentiment else 0.0)
        names_a = {x.name for x in piece.result.aspects}
        names_b = {x.name for x in other.aspects}
        union = names_a | names_b
        overlap.append(len(names_a & names_b) / len(union) if union else 1.0)
    return Agreement(len(same), _avg(same), _avg(overlap))


# --- the reports -------------------------------------------------------------------


def _pct(value: float) -> str:
    return f"{value:.0%}"


def render_summary(
    samples: Sequence[Sample], runs: Sequence[CandidateRun], created: datetime
) -> str:
    """Numbers only: no quotes, no titles, no transcript text (safe to put in docs/)."""
    lines = [
        f"# LLM comparison ({created:%Y-%m-%d %H:%M} UTC)",
        "",
        f"Sample: piece 1 of {len(samples)} videos. Prompt versions and models per candidate "
        "below. Fake ratio = share of evidence quotes not found in the source text.",
        "",
        "## Sample",
        "",
        "| # | Video | Product | Language | Captions | Words | Pieces |",
        "|---|---|---|---|---|---|---|",
    ]
    for number, s in enumerate(samples, start=1):
        lines.append(
            f"| {number} | {s.video_id} | {s.product} | {s.language} | {s.caption_type} "
            f"| {s.words} | {s.parts} |"
        )
    lines += [
        "",
        "## Candidates",
        "",
        "| Candidate | Provider | Model | Prompt | Thinking | Gates |",
        "|---|---|---|---|---|---|",
    ]
    for run in runs:
        c = run.candidate
        problems = gate_failures(run)
        gates = "pass" if not problems else "FAIL: " + "; ".join(problems)
        lines.append(
            f"| {c.name} | {c.provider} | {c.model} | {c.prompt_version} "
            f"| {c.thinking_level or 'default'} | {gates} |"
        )
    for title, language in (("All pieces", None), ("English", "en"), ("Hindi", "hi")):
        lines += [
            "",
            f"## Scores: {title}",
            "",
            "| Candidate | OK | Failed | Skipped | First try | Avg tries | Fake ratio "
            "| Aspects | Claims | Red flags | Tokens in | Tokens out | Seconds |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for run in runs:
            sc = summarize(p for p in run.pieces if language in (None, p.language))
            lines.append(
                f"| {run.candidate.name} | {sc.ok}/{sc.pieces} | {sc.failed} | {sc.skipped} "
                f"| {sc.first_try} | {sc.avg_attempts} | {_pct(sc.fake_ratio)} "
                f"| {sc.avg_aspects} | {sc.avg_claims} | {sc.avg_red_flags} "
                f"| {sc.avg_input_tokens:.0f} | {sc.avg_output_tokens:.0f} | {sc.avg_seconds} |"
            )
    lines += [
        "",
        "## Run cost",
        "",
        "| Candidate | Total time (s, incl. waiting) | Slow-down answers | Server problems |",
        "|---|---|---|---|",
    ]
    for run in runs:
        lines.append(
            f"| {run.candidate.name} | {run.wall_seconds} | {run.rate_limited} "
            f"| {run.server_errors} |"
        )
    if len(runs) > 1:
        lines += [
            "",
            "## Agreement between candidates",
            "",
            "Same overall verdict, and average overlap of aspect names (a rough signal: "
            "'heat' and 'heating' count as different).",
            "",
            "| Candidate A | Candidate B | Pieces both answered | Same verdict | Topic overlap |",
            "|---|---|---|---|---|",
        ]
        for a, b in combinations(runs, 2):
            g = agreement(a, b)
            lines.append(
                f"| {a.candidate.name} | {b.candidate.name} | {g.shared} "
                f"| {_pct(g.same_overall)} | {_pct(g.topic_overlap)} |"
            )
    return "\n".join(lines) + "\n"


def _mark(quote: str, sample: Sample) -> str:
    return "✅" if quote_in_source(quote, sample.text) else "❌ not found"


def render_side_by_side(samples: Sequence[Sample], runs: Sequence[CandidateRun]) -> str:
    """Every candidate's answer per piece, with quotes marked real or not found."""
    lines = [
        "# Side by side (contains YouTube text: keep in data/, never commit)",
        "",
        "For each piece, write which candidate understood it best and any clear mistakes",
        "(wrong sentiment, a misread word, a missed important topic).",
    ]
    for number, sample in enumerate(samples, start=1):
        lines += [
            "",
            f"## {number}. [{sample.language}/{sample.caption_type}] {sample.product}: "
            f"{sample.title}",
            f"Video {sample.video_id}, piece 1 of {sample.parts}",
            "",
            "**Your verdict:** best = ______ ; mistakes seen: ______",
        ]
        for run in runs:
            piece = next((p for p in run.pieces if p.video_id == sample.video_id), None)
            lines += ["", f"### {run.candidate.name}"]
            if piece is None or piece.result is None:
                status = piece.status if piece else "not run"
                error = f": {piece.error}" if piece and piece.error else ""
                lines.append(f"_{status}{error}_")
                continue
            r = piece.result
            lines.append(
                f"Overall: **{r.overall_sentiment}** · tries {piece.attempts} · "
                f"quotes real {piece.verified}/{piece.checked}"
            )
            for a in r.aspects:
                lines.append(
                    f"- {a.name} ({a.sentiment}): \"{a.evidence}\" {_mark(a.evidence, sample)}"
                )
            for c in r.claims:
                lines.append(f"- claim: {c.text} | \"{c.evidence}\" {_mark(c.evidence, sample)}")
            for f in r.red_flags:
                lines.append(
                    f"- RED FLAG {f.type}: {f.description} | \"{f.evidence}\" "
                    f"{_mark(f.evidence, sample)}"
                )
    return "\n".join(lines) + "\n"


def results_json(
    samples: Sequence[Sample], runs: Sequence[CandidateRun], created: datetime
) -> dict[str, Any]:
    def piece_dict(p: PieceResult) -> dict[str, Any]:
        data = asdict(p)
        data["result"] = p.result.model_dump() if p.result else None
        return data

    return {
        "created_at": created.isoformat(),
        "samples": [
            {k: v for k, v in asdict(s).items() if k != "text"} for s in samples
        ],
        "runs": [
            {
                "candidate": asdict(run.candidate),
                "wall_seconds": run.wall_seconds,
                "rate_limited": run.rate_limited,
                "server_errors": run.server_errors,
                "gate_failures": gate_failures(run),
                "summary": asdict(summarize(run.pieces)),
                "pieces": [piece_dict(p) for p in run.pieces],
            }
            for run in runs
        ],
    }


@dataclass(frozen=True)
class OutputPaths:
    folder: Path
    summary: Path
    side_by_side: Path
    results: Path


def write_outputs(
    eval_dir: Path, samples: Sequence[Sample], runs: Sequence[CandidateRun], created: datetime
) -> OutputPaths:
    folder = eval_dir / f"{FOLDER_PREFIX}{created:{FOLDER_TIME_FORMAT}}"
    folder.mkdir(parents=True, exist_ok=True)
    paths = OutputPaths(
        folder, folder / "summary.md", folder / "side_by_side.md", folder / "results.json"
    )
    paths.summary.write_text(render_summary(samples, runs, created), encoding="utf-8")
    paths.side_by_side.write_text(render_side_by_side(samples, runs), encoding="utf-8")
    paths.results.write_text(
        json.dumps(results_json(samples, runs, created), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return paths


def purge_old_evals(
    eval_dir: Path, now: datetime, days: int = KEEP_DAYS, *, prefix: str = FOLDER_PREFIX
) -> list[Path]:
    """Delete <prefix><time> folders (compare-..., accuracy-...) older than `days`: they
    hold YouTube text (NFR-07). Folders with any other name are never touched."""
    removed: list[Path] = []
    if not eval_dir.is_dir():
        return removed
    cutoff = now - timedelta(days=days)
    for folder in eval_dir.iterdir():
        if not folder.is_dir() or not folder.name.startswith(prefix):
            continue
        try:
            created = datetime.strptime(
                folder.name.removeprefix(prefix), FOLDER_TIME_FORMAT
            ).replace(tzinfo=UTC)
        except ValueError:
            continue
        if created < cutoff:
            shutil.rmtree(folder)
            removed.append(folder)
    return removed


# --- command line ------------------------------------------------------------------

ClientFactory = Callable[[Candidate, Settings], LLMClient]


def make_client(candidate: Candidate, settings: Settings) -> LLMClient:
    if candidate.provider == "groq":
        return GroqClient(settings.groq_api_key, model=candidate.model)
    return GeminiClient(
        settings.gemini_api_key, model=candidate.model, thinking_level=candidate.thinking_level
    )


def _key_for(candidate: Candidate, settings: Settings) -> str:
    return settings.groq_api_key if candidate.provider == "groq" else settings.gemini_api_key


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    client_factory: ClientFactory = make_client,
    sleep: Callable[[float], None] = time.sleep,
    timer: Callable[[], float] = time.monotonic,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    out: Callable[[str], None] = print,
) -> int:
    """0: done; 2: usage problem (unknown candidate, missing key, no usable transcripts)."""
    known = {c.name: c for c in CANDIDATES}
    parser = argparse.ArgumentParser(
        prog="python -m launch_radar.compare",
        description="Compare LLM candidates on the same transcript pieces (spends free calls).",
    )
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS_DIR, help="run files folder")
    parser.add_argument("--out", type=Path, default=DEFAULT_EVAL_DIR, help="where to write")
    parser.add_argument(
        "--candidates",
        default=",".join(known),
        help=f"comma-separated names (default: all): {', '.join(known)}",
    )
    parser.add_argument("--per-language", type=int, default=PER_LANGUAGE)
    args = parser.parse_args(argv)

    names = [name.strip() for name in args.candidates.split(",") if name.strip()]
    unknown = [name for name in names if name not in known]
    if unknown or not names:
        out(f"Unknown candidate(s): {', '.join(unknown) or '(none given)'}. Known: "
            f"{', '.join(known)}")
        return 2
    if args.per_language < 1:
        out("--per-language must be at least 1")
        return 2
    chosen = [known[name] for name in names]
    settings = settings or Settings.from_env()
    missing = sorted(
        {("GROQ_API_KEY" if c.provider == "groq" else "GEMINI_API_KEY")
         for c in chosen if not _key_for(c, settings)}
    )
    if missing:
        out(f"Missing in .env: {', '.join(missing)}")
        return 2

    now = clock()
    for folder in purge_old_evals(args.out, now):
        out(f"Deleted old comparison folder {folder}")
    samples = load_samples(args.runs, per_language=args.per_language)
    if not samples:
        out(f"No usable English or Hindi transcripts in {args.runs}")
        return 2
    counts = {lang: sum(s.language == lang for s in samples) for lang in LANGUAGES}
    out(f"Sample: {counts['en']} English + {counts['hi']} Hindi pieces")
    if any(count < args.per_language for count in counts.values()):
        out("Note: fewer usable transcripts than asked for in one language")

    runs = []
    for candidate in chosen:
        out(f"--- {candidate.name} ---")
        runs.append(
            run_candidate(
                candidate,
                client_factory(candidate, settings),
                samples,
                sleep=sleep,
                timer=timer,
                progress=out,
            )
        )
    paths = write_outputs(args.out, samples, runs, now)
    out(f"Summary (numbers only): {paths.summary}")
    out(f"Side by side (for your check): {paths.side_by_side}")
    out(f"All results: {paths.results}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
