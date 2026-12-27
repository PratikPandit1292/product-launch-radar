"""Command line.

    launch-radar collect "iPhone 17" -k camera -k battery
    launch-radar extract "iPhone 17" --limit 3
    launch-radar comments "iPhone 17" --limit 3

Exit codes (the scheduler at M4 relies on them):
    0  the run finished (collect: the run file was written; extract and comments: every
       chosen video was handled, even if some pieces or batches failed: they are listed)
    1  the run failed: not enough quota, YouTube refused the request, no connection, an
       unreadable run file, or (extract, comments) every LLM provider ran out before the end
    2  the command was used wrongly: no API key, an empty product name, or (extract,
       comments) no run file for the product yet
Error messages are one line and never contain the API key.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, TextIO

import httpx

from launch_radar.cache import JsonCache
from launch_radar.collector import DEFAULT_RUNS_DIR, Collector, RunResult
from launch_radar.comments import (
    CommentSummary,
    RunComments,
    default_comment_runner,
    load_run_comments,
)
from launch_radar.config import Settings
from launch_radar.extract import (
    MAIN,
    ExtractSummary,
    RunVideos,
    available_providers,
    default_runner,
    find_latest_run,
    load_run_videos,
)
from launch_radar.logging_setup import setup_logging
from launch_radar.quota import QuotaExceededError, QuotaTracker
from launch_radar.transcripts import YouTubeTranscriptProvider
from launch_radar.youtube import YouTubeClient, error_reason

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


class RunsCollection(Protocol):
    """What the CLI needs from a collector, so tests can pass a fake one."""

    def collect(self, product_name: str, keywords: Sequence[str] = ()) -> RunResult: ...


class ExtractRunning(Protocol):
    """What the CLI needs from an extraction runner, so tests can pass a fake one."""

    def run(
        self,
        run_videos: RunVideos,
        *,
        limit: int | None = None,
        video_ids: Sequence[str] = (),
        redo: bool = False,
    ) -> ExtractSummary: ...


class CommentRunning(Protocol):
    """What the CLI needs from a comment runner, so tests can pass a fake one."""

    def run(
        self, source: RunComments, *, limit: int | None = None, redo: bool = False
    ) -> CommentSummary: ...


def default_collector(settings: Settings) -> RunsCollection:
    return Collector(
        YouTubeClient(settings.youtube_api_key, QuotaTracker()),
        YouTubeTranscriptProvider(),
        JsonCache(),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="launch-radar", description="Track how a product launch is received on YouTube."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser(
        "collect", help="collect videos, comments and transcripts for one product"
    )
    collect.add_argument("product", help='product name, e.g. "iPhone 17"')
    collect.add_argument(
        "-k",
        "--keyword",
        dest="keywords",
        metavar="KEYWORD",
        action="append",
        default=[],
        help="extra search keyword (repeatable), e.g. -k camera -k battery",
    )
    extract = commands.add_parser(
        "extract", help="find aspects, sentiment and claims in one product's transcripts (LLM)"
    )
    extract.add_argument("product", help='product name, e.g. "iPhone 17"')
    extract.add_argument(
        "--limit", type=_positive_int, metavar="N", help="only the first N videos of the run"
    )
    extract.add_argument(
        "--video",
        dest="video_ids",
        metavar="VIDEO_ID",
        action="append",
        default=[],
        help="only this video (repeatable)",
    )
    extract.add_argument(
        "--redo", action="store_true", help="extract again even if a video is already done"
    )
    extract.add_argument(
        "--run", type=Path, metavar="PATH", help="run file to use (default: the newest)"
    )
    comments = commands.add_parser(
        "comments", help="label every comment of one product with sentiment and topics (LLM)"
    )
    comments.add_argument("product", help='product name, e.g. "iPhone 17"')
    comments.add_argument(
        "--limit", type=_positive_int, metavar="N", help="only the first N videos of the run"
    )
    comments.add_argument(
        "--redo", action="store_true", help="label again even if comments are already done"
    )
    comments.add_argument(
        "--run", type=Path, metavar="PATH", help="run file to use (default: the newest)"
    )
    return parser


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def print_summary(run: RunResult, out: TextIO) -> None:
    s, c = run.summary, run.summary.counts
    seconds = sum(s.stage_seconds.values())
    print(f"Run file    : {run.path}", file=out)
    print(f"Took        : {seconds:.0f} s", file=out)
    print(
        f"Quota used  : {s.quota['search_calls_used']} searches, {s.quota['units_used']} units",
        file=out,
    )
    print(
        f"Videos      : {c.get('videos', 0)} (full {c.get('quality_full', 0)}, "
        f"partial {c.get('quality_partial', 0)}, "
        f"metadata only {c.get('quality_metadata_only', 0)})",
        file=out,
    )
    print(f"Comments    : {c.get('comments', 0)}", file=out)
    print(
        f"Transcripts : ok {c.get('transcripts_ok', 0)}, "
        f"no captions {c.get('transcripts_no_captions', 0)}, "
        f"blocked {c.get('transcripts_blocked', 0)}, error {c.get('transcripts_error', 0)}",
        file=out,
    )


def print_extract_summary(s: ExtractSummary, out: TextIO) -> None:
    c = s.counts
    done = sum(c.get(f"videos_{k}", 0) for k in ("ok", "partial", "failed"))
    print(f"Run file    : {s.run_path}", file=out)
    print(f"Saved in    : {s.out_dir}", file=out)
    print(f"Took        : {s.seconds:.0f} s", file=out)
    print(
        f"Videos      : {done} extracted (ok {c.get('videos_ok', 0)}, "
        f"partial {c.get('videos_partial', 0)}, failed {c.get('videos_failed', 0)}), "
        f"{c.get('videos_already_done', 0)} already done, "
        f"{c.get('videos_not_done', 0)} not done",
        file=out,
    )
    print(
        f"Skipped     : {c.get('no_transcript', 0)} without transcript, "
        f"{c.get('other_language', 0)} in another language"
        + (f", {c['not_in_run_file']} not in the run file" if c.get("not_in_run_file") else ""),
        file=out,
    )
    models = ", ".join(f"{m} {n}" for m, n in sorted(s.pieces_by_model.items())) or "none"
    print(
        f"Pieces      : ok {c.get('pieces_ok', 0)}, failed {c.get('pieces_failed', 0)} "
        f"(by model: {models})",
        file=out,
    )
    print(
        f"Quotes real : {c.get('quotes_real', 0)} of {c.get('quotes_checked', 0)} "
        "(the others were removed)",
        file=out,
    )
    for line in s.failed:
        print(f"Failed      : {line}", file=out)


def main(
    argv: Sequence[str] | None = None,
    load_settings: Callable[[], Settings] = Settings.from_env,
    make_collector: Callable[[Settings], RunsCollection] = default_collector,
    out: TextIO | None = None,
    err: TextIO | None = None,
    make_runner: Callable[[Settings, Callable[[str], None]], ExtractRunning] = default_runner,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    make_comment_runner: Callable[
        [Settings, Callable[[str], None]], CommentRunning
    ] = default_comment_runner,
) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    args = build_parser().parse_args(argv)

    settings = load_settings()
    setup_logging(settings.log_level)
    product = " ".join(args.product.split())
    if not product:
        print("Error: product name cannot be empty", file=err)
        return EXIT_USAGE
    if args.command == "extract":
        return run_extract(args, product, settings, make_runner, runs_dir, out, err)
    if args.command == "comments":
        return run_comments(args, product, settings, make_comment_runner, runs_dir, out, err)
    if not settings.youtube_api_key:
        print("Error: YOUTUBE_API_KEY is not set. Add it to .env (see .env.example)", file=err)
        return EXIT_USAGE

    try:
        run = make_collector(settings).collect(product, args.keywords)
    except QuotaExceededError as exc:
        print(f"Error: not enough quota for this run: {exc}", file=err)
        return EXIT_FAILED
    except httpx.HTTPStatusError as exc:
        reason = error_reason(exc.response) or exc.response.reason_phrase
        code = exc.response.status_code
        print(f"Error: YouTube refused the request (HTTP {code}: {reason})", file=err)
        return EXIT_FAILED
    except httpx.TransportError as exc:
        print(f"Error: could not reach YouTube ({type(exc).__name__})", file=err)
        return EXIT_FAILED
    except KeyboardInterrupt:
        print("Stopped. Everything fetched so far is in the cache.", file=err)
        return EXIT_FAILED

    print_summary(run, out)
    return EXIT_OK


def _llm_run_file(
    args: argparse.Namespace, product: str, settings: Settings, runs_dir: Path, err: TextIO
) -> Path | None:
    """The run file to analyse, after checking an LLM key is set; None (message printed)
    when the command cannot start."""
    providers = available_providers(settings)
    if not providers:
        print(
            "Error: no LLM key is set. Add GEMINI_API_KEY and/or GROQ_API_KEY to .env "
            "(see .env.example)",
            file=err,
        )
        return None
    if MAIN not in providers:
        print("Warning: GEMINI_API_KEY is not set, so only the backup (Groq) is used", file=err)
    run_path: Path | None = args.run or find_latest_run(product, runs_dir)
    if run_path is None or not run_path.is_file():
        where = run_path or runs_dir
        print(
            f'Error: no run file found ({where}). Run: launch-radar collect "{product}"',
            file=err,
        )
        return None
    return run_path


def run_extract(
    args: argparse.Namespace,
    product: str,
    settings: Settings,
    make_runner: Callable[[Settings, Callable[[str], None]], ExtractRunning],
    runs_dir: Path,
    out: TextIO,
    err: TextIO,
) -> int:
    run_path = _llm_run_file(args, product, settings, runs_dir, err)
    if run_path is None:
        return EXIT_USAGE
    try:
        run_videos = load_run_videos(run_path)
    except ValueError as exc:
        print(f"Error: {exc}", file=err)
        return EXIT_FAILED

    def progress(line: str) -> None:
        print(line, file=out, flush=True)

    try:
        summary = make_runner(settings, progress).run(
            run_videos, limit=args.limit, video_ids=args.video_ids, redo=args.redo
        )
    except KeyboardInterrupt:
        print("Stopped. Finished videos are saved; run again to continue.", file=err)
        return EXIT_FAILED

    print_extract_summary(summary, out)
    if summary.stopped:
        print(f"Error: stopped early, every LLM provider is out: {summary.stopped}", file=err)
        print("Finished videos are saved; run again later to continue.", file=err)
        return EXIT_FAILED
    return EXIT_OK


def print_comment_summary(s: CommentSummary, out: TextIO) -> None:
    c = s.counts
    done = sum(c.get(f"videos_{k}", 0) for k in ("ok", "partial", "failed"))
    print(f"Run file    : {s.run_path}", file=out)
    print(f"Saved in    : {s.out_dir}", file=out)
    print(f"Took        : {s.seconds:.0f} s", file=out)
    print(
        f"Prepared    : {c.get('prep_kept', 0)} comments to label "
        f"({c.get('prep_lang_other', 0)} in other languages and "
        f"{c.get('prep_duplicates_removed', 0)} copies left out)",
        file=out,
    )
    print(
        f"Videos      : {done} labelled (ok {c.get('videos_ok', 0)}, "
        f"partial {c.get('videos_partial', 0)}, failed {c.get('videos_failed', 0)}), "
        f"{c.get('videos_already_done', 0)} already done, "
        f"{c.get('videos_not_done', 0)} not done",
        file=out,
    )
    print(
        f"Comments    : {c.get('comments_ok', 0)} labelled, "
        f"{c.get('comments_failed', 0)} failed, "
        f"{c.get('comments_already_done', 0)} already done",
        file=out,
    )
    print(
        f"Sentiment   : positive {c.get('sentiment_positive', 0)}, "
        f"neutral {c.get('sentiment_neutral', 0)}, negative {c.get('sentiment_negative', 0)}, "
        f"red flags {c.get('red_flags', 0)}",
        file=out,
    )
    models = ", ".join(f"{m} {n}" for m, n in sorted(s.batches_by_model.items())) or "none"
    print(
        f"Batches     : ok {c.get('batches_ok', 0)}, failed {c.get('batches_failed', 0)} "
        f"(by model: {models})",
        file=out,
    )
    for line in s.failed:
        print(f"Failed      : {line}", file=out)


def run_comments(
    args: argparse.Namespace,
    product: str,
    settings: Settings,
    make_runner: Callable[[Settings, Callable[[str], None]], CommentRunning],
    runs_dir: Path,
    out: TextIO,
    err: TextIO,
) -> int:
    run_path = _llm_run_file(args, product, settings, runs_dir, err)
    if run_path is None:
        return EXIT_USAGE
    try:
        source = load_run_comments(run_path)
    except ValueError as exc:
        print(f"Error: {exc}", file=err)
        return EXIT_FAILED

    def progress(line: str) -> None:
        print(line, file=out, flush=True)

    try:
        summary = make_runner(settings, progress).run(source, limit=args.limit, redo=args.redo)
    except KeyboardInterrupt:
        print("Stopped. Finished videos are saved; run again to continue.", file=err)
        return EXIT_FAILED

    print_comment_summary(summary, out)
    if summary.stopped:
        print(f"Error: stopped early, every LLM provider is out: {summary.stopped}", file=err)
        print("Finished videos are saved; run again later to continue.", file=err)
        return EXIT_FAILED
    return EXIT_OK
