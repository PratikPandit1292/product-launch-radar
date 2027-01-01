"""Command line.

    launch-radar watch "iPhone 18" --launch 2027-09-18 -k camera
    launch-radar watch
    launch-radar history "iPhone 17"
    launch-radar collect "iPhone 17" -k camera -k battery
    launch-radar extract "iPhone 17" --limit 3
    launch-radar comments "iPhone 17" --limit 3
    launch-radar topics "iPhone 17"
    launch-radar totals "iPhone 17"
    launch-radar report "iPhone 17"
    launch-radar run
    launch-radar run --dry-run
    launch-radar schedule on --at 19:00
    launch-radar schedule status
    launch-radar schedule off
    launch-radar db upgrade
    launch-radar db status
    launch-radar db import
    launch-radar db backup
    launch-radar db restore data/backups/<file> --yes

Exit codes (the scheduler at M4 relies on them):
    0  the run finished (collect: the run file was written, or the product is outside its
       28 days, so there was nothing to do; watch: saved or listed; extract and comments: every
       chosen video was handled, even if some pieces or batches failed: they are listed;
       topics: the mapping was saved, or was already up to date; totals: the counts were saved;
       report: the report was saved, even if some topic cards failed: they are listed;
       run: everything due was done, nothing was due, or another run is still busy;
       schedule: switched on or off, or its status shown)
    1  the run failed: not enough quota, YouTube refused the request, no connection, an
       unreadable run file, or (extract, comments) every LLM provider ran out before the end,
       (topics) no LLM answer could be used, or --move named something that does not exist,
       (report) every LLM provider ran out before the last card (the report is saved), or
       the database cannot be reached, is not up to date or refused the change,
       (db backup, db restore) PostgreSQL's own programs failed or the file is no backup,
       or (run) at least one product has to be tried again, or (schedule) Windows refused or
       the folder has no .env
    2  the command was used wrongly: no API key, an empty product name, (watch) no launch
       date or one whose 28 days are already over, (history) no runs yet, (extract,
       comments) no run for the product yet, (topics, totals, report) nothing labelled
       yet, (report) no topics yet, or no usable DATABASE_URL
Error messages are one line and never contain the API key.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import fields
from datetime import UTC, date, datetime, time
from pathlib import Path
from types import FrameType
from typing import Any, Protocol, TextIO, TypeVar, cast

import httpx

from launch_radar.cache import JsonCache
from launch_radar.cleanup import clean_up
from launch_radar.collector import DEFAULT_RUNS_DIR, Collector, RunResult
from launch_radar.comments import (
    CommentSummary,
    RunComments,
    default_comment_runner,
    run_comments_from_record,
)
from launch_radar.config import Settings
from launch_radar.daily import DailyRun, Step, Steps, due_products
from launch_radar.db import (
    DatabaseError,
    DatabaseStatus,
    connect,
    require_up_to_date,
    status,
    upgrade,
)
from launch_radar.db.backup import (
    BackupError,
    Dump,
    daily_backup,
    list_backups,
    make_backup,
    pg_dump,
)
from launch_radar.db.importer import DEFAULT_DATA_DIR, Importer, ImportResult
from launch_radar.db.restore import check_backup, restore
from launch_radar.db.store import NoDatabaseError, OpenStore, RunInfo, Store, open_store
from launch_radar.extract import (
    MAIN,
    ExtractSummary,
    RunVideos,
    available_providers,
    default_runner,
    read_run_file,
    run_file_path,
    run_videos_from_record,
)
from launch_radar.llm import LLMError
from launch_radar.logging_setup import LOG_FORMAT, setup_logging
from launch_radar.quota import QuotaExceededError, QuotaTracker, quota_day_start
from launch_radar.report import NoTopicsError, ReportResult, default_report_builder
from launch_radar.topics import (
    OTHER,
    NoTopicNamesError,
    TopicResult,
    default_topic_merger,
    load_topic_map,
    move_names,
)
from launch_radar.totals import (
    FEW,
    NothingToCountError,
    Split,
    Totals,
    build_totals,
    iso_week,
    split,
)
from launch_radar.transcripts import YouTubeTranscriptProvider
from launch_radar.window import WINDOW_DAYS, WatchedProduct, Window
from launch_radar.windows_task import DEFAULT_START, ScheduleError, WindowsTask
from launch_radar.youtube import YouTubeClient, error_reason

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2

T = TypeVar("T")


class RunsCollection(Protocol):
    """What the CLI needs from a collector, so tests can pass a fake one."""

    def collect(
        self, product_name: str, keywords: Sequence[str] = (), window: Window | None = None
    ) -> RunResult: ...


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


class ReportBuilding(Protocol):
    """What the CLI needs from a report builder, so tests can pass a fake one."""

    def run(self, product: str) -> ReportResult: ...


class TopicMerging(Protocol):
    """What the CLI needs from a topic merger, so tests can pass a fake one."""

    def run(self, product: str, *, fresh: bool = False) -> TopicResult: ...


def default_collector(settings: Settings, store: Store) -> RunsCollection:
    searches, units = store.quota_used_since(quota_day_start(datetime.now(UTC)))
    quota = QuotaTracker(search_calls_before=searches, units_before=units)
    return Collector(
        YouTubeClient(settings.youtube_api_key, quota),
        YouTubeTranscriptProvider(),
        JsonCache(),
        store=store,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="launch-radar", description="Track how a product launch is received on YouTube."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    watch = commands.add_parser(
        "watch", help=f"start monitoring a product for {WINDOW_DAYS} days, or list the products"
    )
    watch.add_argument("product", nargs="?", help="product name; leave it out to list them all")
    watch.add_argument(
        "--launch", type=_date, metavar="YYYY-MM-DD", help="launch date: day 1 of the window"
    )
    watch.add_argument(
        "-k", "--keyword", dest="keywords", metavar="KEYWORD", action="append", default=[],
        help="extra search keyword for every run (repeatable); without it, saved ones stay",
    )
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
        help="extra search keyword (repeatable), e.g. -k camera -k battery; without it, a "
        "watched product uses its saved keywords",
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
        "--run", type=Path, metavar="PATH",
        help="use this run file (default: the newest run in the database)",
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
        "--run", type=Path, metavar="PATH",
        help="use this run file (default: the newest run in the database)",
    )
    topics = commands.add_parser(
        "topics", help="merge one product's topic names into 6 to 10 standard topics (LLM)"
    )
    topics.add_argument("product", help='product name, e.g. "iPhone 17"')
    how = topics.add_mutually_exclusive_group()
    how.add_argument(
        "--move",
        nargs=2,
        dest="moves",
        metavar=("NAME", "TOPIC"),
        action="append",
        default=[],
        help="put a name under another standard topic, or 'other' (repeatable, no LLM call), "
        'e.g. --move "battery life" battery',
    )
    how.add_argument(
        "--fresh",
        action="store_true",
        help="group every name from scratch instead of keeping the saved topics",
    )
    totals = commands.add_parser(
        "totals",
        help="count opinions per topic, source, language, sponsorship and day (no LLM)",
    )
    totals.add_argument("product", help='product name, e.g. "iPhone 17"')
    report = commands.add_parser(
        "report", help="write the report: a card per topic with numbers, reasons and links (LLM)"
    )
    report.add_argument("product", help='product name, e.g. "iPhone 17"')
    history = commands.add_parser(
        "history", help="list a product's collection runs, newest first, failed ones too"
    )
    history.add_argument("product", help='product name, e.g. "iPhone 17"')
    run = commands.add_parser(
        "run", help="do everything that is due today for every watched product (the scheduler)"
    )
    run.add_argument(
        "--dry-run", action="store_true", help="only say what is due; change nothing"
    )
    schedule = commands.add_parser(
        "schedule", help="let Windows start `launch-radar run` every evening"
    )
    schedule.add_argument(
        "action", choices=("on", "off", "status"),
        help="on: make or replace the Windows task; off: remove it; status: show the next and "
        "last start",
    )
    schedule.add_argument(
        "--at", type=_clock_time, metavar="HH:MM",
        help=f"on: the first start of the evening (default: {DEFAULT_START:%H:%M}); second "
        "tries follow 2 and 4 hours later",
    )
    db = commands.add_parser("db", help="set up or check the PostgreSQL database")
    db.add_argument(
        "action",
        choices=("upgrade", "status", "import", "backup", "restore"),
        help="upgrade: build the tables or bring them up to date; status: show version and "
        "rows; import: copy the saved JSON files into the database (safe to repeat); backup: "
        "save the whole database in data/backups (`launch-radar run` does it daily); restore: "
        "replace everything in the database with a backup",
    )
    db.add_argument(
        "file", nargs="?", type=Path, help="restore: the backup, e.g. data/backups/<name>.dump"
    )
    db.add_argument(
        "--yes", action="store_true",
        help="restore: really do it; without it, only say what would happen",
    )
    db.add_argument(
        "--no-safety-backup", action="store_true",
        help="restore: do not back up the current database first, for when it is broken",
    )
    db.add_argument(
        "--data", type=Path, default=DEFAULT_DATA_DIR, metavar="PATH",
        help="import, backup and restore: the data folder (default: data)",
    )
    return parser


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a date like 2027-01-15") from None


def _clock_time(value: str) -> time:
    try:
        return datetime.strptime(value, "%H:%M").time()
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a time like 19:00") from None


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
    if c.get("monitoring_run"):
        print(
            f"Since before: {c.get('videos_new', 0)} new videos, "
            f"{c.get('videos_refreshed', 0)} with new comments, "
            f"{c.get('videos_tried_again', 0)} tried again",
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
    make_collector: Callable[[Settings, Store], RunsCollection] = default_collector,
    out: TextIO | None = None,
    err: TextIO | None = None,
    make_runner: Callable[
        [Settings, Callable[[str], None], Store], ExtractRunning
    ] = default_runner,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    make_comment_runner: Callable[
        [Settings, Callable[[str], None], Store], CommentRunning
    ] = default_comment_runner,
    make_topic_merger: Callable[[Settings, Store], TopicMerging] = default_topic_merger,
    count_totals: Callable[[str, Store], Totals] = build_totals,
    make_report_builder: Callable[
        [Settings, Callable[[str], None], Store], ReportBuilding
    ] = default_report_builder,
    open_store: OpenStore = open_store,
    today: Callable[[], date] = date.today,
    data_dir: Path = DEFAULT_DATA_DIR,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    task: WindowsTask | None = None,
    dump: Dump = pg_dump,
) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    args = build_parser().parse_args(argv)

    settings = load_settings()
    setup_logging(settings.log_level)
    if args.command == "db":
        if args.action == "restore":
            return run_restore(args, settings, clock(), dump, out, err)
        if args.file or args.yes or args.no_safety_backup:
            print("Error: a file, --yes and --no-safety-backup only go with `db restore`",
                  file=err)
            return EXIT_USAGE
        return run_db(args.action, settings, out, err, args.data, clock(), dump)
    if args.command == "schedule":
        return run_schedule(args, task or WindowsTask(), data_dir, clock(), out, err)
    if args.command == "watch" and args.product is None:
        return list_products(args, settings, open_store, today(), out, err)
    day = today()

    def command(args: argparse.Namespace, name: str, out: TextIO, err: TextIO) -> int:
        """A command that is also a step of `run`."""
        if args.command == "extract":
            return run_extract(args, name, settings, make_runner, open_store, runs_dir, out, err)
        if args.command == "comments":
            return run_comments(
                args, name, settings, make_comment_runner, open_store, runs_dir, out, err
            )
        if args.command == "topics":
            return run_topics(args, name, settings, make_topic_merger, open_store, out, err)
        if args.command == "totals":
            return run_totals(name, settings, count_totals, open_store, out, err)
        if args.command == "report":
            return run_report(name, settings, make_report_builder, open_store, out, err)
        return run_collect(args, name, settings, make_collector, open_store, day, out, err)

    if args.command == "run":
        if args.dry_run:
            return show_due(settings, open_store, day, out, err)

        def steps(out: TextIO, err: TextIO) -> Steps:
            def step(command_name: str) -> Step:
                return lambda name: command(
                    build_parser().parse_args([command_name, "--", name]), name, out, err)

            return Steps(*(step(field.name) for field in fields(Steps)))

        with _log_file(data_dir / "logs", clock()) as log:
            return run_due(settings, steps, open_store, day, data_dir, clock, dump,
                           cast(TextIO, Tee(log, out)), cast(TextIO, Tee(log, err)))
    product = " ".join(args.product.split())
    if not product:
        print("Error: product name cannot be empty", file=err)
        return EXIT_USAGE
    if args.command == "watch":
        return run_watch(args, product, settings, open_store, today(), out, err)
    if args.command == "history":
        return run_history(product, settings, open_store, out, err)
    return command(args, product, out, err)


def _window_text(product: WatchedProduct, today: date) -> str:
    window = product.window
    if window is None:
        return "no launch date, so no end"
    dates = f"{window.start} to {window.end}"
    phase = window.phase(today)
    if phase == "open":
        return f"{dates}, day {window.day(today)} of {WINDOW_DAYS}"
    return f"{dates}, {'not started yet' if phase == 'upcoming' else 'finished'}"


def list_products(
    args: argparse.Namespace, settings: Settings, open_store: OpenStore, today: date,
    out: TextIO, err: TextIO,
) -> int:
    if args.launch or args.keywords:
        print("Error: say which product, e.g. launch-radar watch \"iPhone 18\" --launch ...",
              file=err)
        return EXIT_USAGE

    def work(store: Store) -> int:
        products = store.load_products()
        for product in products:
            print(f"{product.name}: {_window_text(product, today)}", file=out)
        if not products:
            print('No products yet. Add one: launch-radar watch "iPhone 18" --launch YYYY-MM-DD',
                  file=out)
        return EXIT_OK

    return _with_store(settings, open_store, err, work)


def run_watch(
    args: argparse.Namespace, product: str, settings: Settings, open_store: OpenStore,
    today: date, out: TextIO, err: TextIO,
) -> int:
    if args.launch is None:
        print("Error: a launch date is needed: --launch YYYY-MM-DD", file=err)
        return EXIT_USAGE
    window = Window.from_launch(args.launch)
    if window.phase(today) == "over":
        print(
            f"Error: its {WINDOW_DAYS} days already ended on {window.end}, so there is nothing "
            f'to monitor. For a one-time look: launch-radar collect "{product}"',
            file=err,
        )
        return EXIT_USAGE
    keywords = [word for word in (" ".join(k.split()) for k in args.keywords) if word]

    def work(store: Store) -> int:
        saved = store.watch_product(product, window, keywords)
        print(f"Watching    : {saved.name}", file=out)
        print(f"Window      : {_window_text(saved, today)}", file=out)
        print(f"Keywords    : {', '.join(saved.keywords) or 'none'}", file=out)
        return EXIT_OK

    return _with_store(settings, open_store, err, work)


def _run_line(run: RunInfo) -> str:
    started = run.started_at.astimezone().strftime("%Y-%m-%d %H:%M")
    quota = f"{run.search_calls} searches, {run.units} units"
    if run.status == "ok":
        return f"{started}  ok      {run.videos} videos, {run.comments} comments, {quota}"
    if run.status == "failed":
        return f"{started}  failed  {run.error} ({quota})"
    return f"{started}  not finished: still running, or it was killed (up to {quota})"


def run_history(
    product: str, settings: Settings, open_store: OpenStore, out: TextIO, err: TextIO
) -> int:
    def work(store: Store) -> int:
        runs = store.load_history(product)
        if not runs:
            print(f'Error: no runs yet. Run: launch-radar collect "{product}"', file=err)
            return EXIT_USAGE
        for run in runs:
            print(_run_line(run), file=out)
        return EXIT_OK

    return _with_store(settings, open_store, err, work)


def _outside_window(watched: WatchedProduct | None, store: Store, today: date) -> str:
    """Why this product is not collected today, or "" if it is. A product whose window is
    over is marked completed (FR-21)."""
    if watched is None or watched.window is None:
        return ""
    phase = watched.window.phase(today)
    if phase == "upcoming":
        return f"monitoring of {watched.name} starts on its launch date, {watched.window.start}"
    if phase == "over":
        if not watched.completed:
            store.complete_product(watched.name)
        return f"the {WINDOW_DAYS} days of {watched.name} ended on {watched.window.end}"
    return ""


def run_collect(
    args: argparse.Namespace,
    product: str,
    settings: Settings,
    make_collector: Callable[[Settings, Store], RunsCollection],
    open_store: OpenStore,
    today: date,
    out: TextIO,
    err: TextIO,
) -> int:
    if not settings.youtube_api_key:
        print("Error: YOUTUBE_API_KEY is not set. Add it to .env (see .env.example)", file=err)
        return EXIT_USAGE

    collecting = False
    try:
        with open_store(settings) as store:
            watched = store.load_product(product)
            reason = _outside_window(watched, store, today)
            if reason:
                print(f"Nothing to collect: {reason}.", file=out)
                return EXIT_OK
            window = watched.window if watched is not None else None
            saved = watched.keywords if watched is not None and window is not None else ()
            collecting = True
            run = make_collector(settings, store).collect(
                product, args.keywords or list(saved), window)
    except NoDatabaseError as exc:
        print(f"Error: {exc}", file=err)
        return EXIT_USAGE
    except DatabaseError as exc:
        print(f"Error: {exc}", file=err)
        if collecting:
            print(
                "If a run file was written in data/runs, copy it into the database soon with: "
                "launch-radar db import",
                file=err,
            )
        return EXIT_FAILED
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


def _llm_keys_ok(settings: Settings, err: TextIO) -> bool:
    """False (message printed) when no LLM key is set; warns when only the backup is."""
    providers = available_providers(settings)
    if not providers:
        print(
            "Error: no LLM key is set. Add GEMINI_API_KEY and/or GROQ_API_KEY to .env "
            "(see .env.example)",
            file=err,
        )
        return False
    if MAIN not in providers:
        print("Warning: GEMINI_API_KEY is not set, so only the backup (Groq) is used", file=err)
    return True


class NoRunError(Exception):
    """The product has no run to analyse yet."""


def _read_run(
    args: argparse.Namespace, product: str, store: Store, runs_dir: Path
) -> tuple[Any, Path]:
    """The run to analyse, as (record, path of its run file): the file given with --run, or
    the newest run in the database. Raises `NoRunError`, or `ValueError` if unreadable."""
    if args.run is not None:
        if not args.run.is_file():
            raise NoRunError(str(args.run))
        return read_run_file(args.run), args.run
    record = store.load_run(product)
    if record is None:
        raise NoRunError("in the database")
    return record, run_file_path(record, runs_dir)


def _analyse_run(
    args: argparse.Namespace,
    product: str,
    settings: Settings,
    open_store: OpenStore,
    runs_dir: Path,
    err: TextIO,
    parse: Callable[[Any, Path], T],
    work: Callable[[Store, T], int],
) -> int:
    """What `extract` and `comments` share: check the keys, open the database, read the run,
    then `work` on it. The database stays open until the work is done."""
    if not _llm_keys_ok(settings, err):
        return EXIT_USAGE
    working = False
    try:
        with open_store(settings) as store:
            try:
                source = parse(*_read_run(args, product, store, runs_dir))
            except NoRunError as exc:
                print(
                    f'Error: no run found ({exc}). Run: launch-radar collect "{product}"',
                    file=err,
                )
                return EXIT_USAGE
            except ValueError as exc:
                print(f"Error: {exc}", file=err)
                return EXIT_FAILED
            working = True
            return work(store, source)
    except NoDatabaseError as exc:
        print(f"Error: {exc}", file=err)
        return EXIT_USAGE
    except DatabaseError as exc:
        print(f"Error: {exc}", file=err)
    except KeyboardInterrupt:
        print("Stopped.", file=err)
    if working:
        print("Finished videos are saved; run again to continue.", file=err)
    return EXIT_FAILED


def run_extract(
    args: argparse.Namespace,
    product: str,
    settings: Settings,
    make_runner: Callable[[Settings, Callable[[str], None], Store], ExtractRunning],
    open_store: OpenStore,
    runs_dir: Path,
    out: TextIO,
    err: TextIO,
) -> int:
    def progress(line: str) -> None:
        print(line, file=out, flush=True)

    def work(store: Store, run_videos: RunVideos) -> int:
        summary = make_runner(settings, progress, store).run(
            run_videos, limit=args.limit, video_ids=args.video_ids, redo=args.redo
        )
        print_extract_summary(summary, out)
        return _stopped_early(summary.stopped, err)

    return _analyse_run(
        args, product, settings, open_store, runs_dir, err, run_videos_from_record, work
    )


def _stopped_early(reason: str, err: TextIO) -> int:
    """The exit code, with the message when every LLM provider ran out."""
    if not reason:
        return EXIT_OK
    print(f"Error: stopped early, every LLM provider is out: {reason}", file=err)
    print("Finished videos are saved; run again later to continue.", file=err)
    return EXIT_FAILED


def print_comment_summary(s: CommentSummary, out: TextIO) -> None:
    c = s.counts
    done = sum(c.get(f"videos_{k}", 0) for k in ("ok", "partial", "failed"))
    print(f"Run file    : {s.run_path}", file=out)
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
    make_runner: Callable[[Settings, Callable[[str], None], Store], CommentRunning],
    open_store: OpenStore,
    runs_dir: Path,
    out: TextIO,
    err: TextIO,
) -> int:
    def progress(line: str) -> None:
        print(line, file=out, flush=True)

    def work(store: Store, source: RunComments) -> int:
        summary = make_runner(settings, progress, store).run(
            source, limit=args.limit, redo=args.redo
        )
        print_comment_summary(summary, out)
        return _stopped_early(summary.stopped, err)

    return _analyse_run(
        args, product, settings, open_store, runs_dir, err, run_comments_from_record, work
    )


def print_topic_result(r: TopicResult, out: TextIO) -> None:
    mentions = sum(r.counts.values())
    sent = (
        f"grouped by {r.model}" if r.model else "nothing new, so nothing was sent to the LLM"
    )
    print(
        f"Names       : {len(r.counts)} different ({mentions} uses), {r.new_names} new, {sent}",
        file=out,
    )
    print(f"Topics      : {len(r.topic_map.topics)} standard topics, plus '{OTHER}'", file=out)
    totals = r.topic_counts()
    width = max(len(name) for name in totals)
    groups = [*r.topic_map.topics.items(), (OTHER, r.topic_map.other)]
    for topic, members in sorted(groups, key=lambda g: (g[0] == OTHER, -totals[g[0]], g[0])):
        used = sorted((m for m in members if r.counts[m]), key=lambda m: (-r.counts[m], m))
        listed = ", ".join(f"{m} {r.counts[m]}" for m in used) or "-"
        print(f"  {topic:<{width}}  {totals[topic]:>4}  {listed}", file=out)
    for note in r.notes:
        print(f"Note        : {note}", file=out)


def _with_store(
    settings: Settings, open_store: OpenStore, err: TextIO, work: Callable[[Store], int]
) -> int:
    """Run `work` with the database open; a database problem is one line and an exit code."""
    try:
        with open_store(settings) as store:
            return work(store)
    except NoDatabaseError as exc:
        print(f"Error: {exc}", file=err)
        return EXIT_USAGE
    except DatabaseError as exc:
        print(f"Error: {exc}", file=err)
        return EXIT_FAILED


def _nothing_analysed(product: str, err: TextIO) -> int:
    print(
        f"Error: nothing analysed or labelled for {product!r} yet. Run: "
        f'launch-radar comments "{product}" and/or launch-radar extract "{product}"',
        file=err,
    )
    return EXIT_USAGE


def run_topics(
    args: argparse.Namespace,
    product: str,
    settings: Settings,
    make_merger: Callable[[Settings, Store], TopicMerging],
    open_store: OpenStore,
    out: TextIO,
    err: TextIO,
) -> int:
    if args.moves:
        return _with_store(settings, open_store, err,
                           lambda store: _move_names(product, args.moves, store, out, err))
    if not _llm_keys_ok(settings, err):
        return EXIT_USAGE

    def work(store: Store) -> int:
        try:
            result = make_merger(settings, store).run(product, fresh=args.fresh)
        except NoTopicNamesError:
            return _nothing_analysed(product, err)
        except LLMError as exc:
            print(f"Error: could not group the topics: {exc}", file=err)
            return EXIT_FAILED
        except KeyboardInterrupt:
            print("Stopped. The saved topics were not changed.", file=err)
            return EXIT_FAILED
        print_topic_result(result, out)
        return EXIT_OK

    return _with_store(settings, open_store, err, work)


def _no_topics(product: str, err: TextIO) -> int:
    print(f'Error: no topics yet. Run: launch-radar topics "{product}"', file=err)
    return EXIT_USAGE


def _move_names(
    product: str, moves: Sequence[Sequence[str]], store: Store, out: TextIO, err: TextIO
) -> int:
    topic_map = load_topic_map(store, product)
    if topic_map is None:
        return _no_topics(product, err)
    try:
        topic_map, notes = move_names(topic_map, moves, datetime.now(UTC))
    except ValueError as exc:
        print(f"Error: {exc}. Nothing was changed.", file=err)
        return EXIT_FAILED
    store.save_topic_map(topic_map.to_record())
    for note in notes:
        print(f"Topics      : {note}", file=out)
    print(f'Next        : launch-radar report "{product}" uses the new topics', file=out)
    return EXIT_OK


WEEKS_SHOWN = 8


def _pct(part: Split, sentiment: str = "negative") -> str:
    return "-" if part.total == 0 else f"{part.share(sentiment):.0%} ({part.total})"


def _three(part: Split) -> str:
    return (
        f"{part.share('positive'):.0%} positive, {part.share('neutral'):.0%} neutral, "
        f"{part.share('negative'):.0%} negative ({part.total})"
    )


def print_totals(t: Totals, out: TextIO) -> None:
    based, rows, overall = t.record["based_on"], t.aspect_rows, t.overall_rows
    print(
        f"Based on    : {based['comments']} comments under {based['videos_with_comments']} "
        f"videos, {based['videos']} video reviews",
        file=out,
    )
    audience, reviewers = split(overall, source="comment"), split(overall, source="video")
    print(f"Audience    : {_three(audience)}", file=out)
    print(
        f"Reviewers   : {reviewers.positive} positive, {reviewers.neutral} neutral, "
        f"{reviewers.negative} negative",
        file=out,
    )
    if based["sponsored_videos"]:
        print(
            f"Sponsored   : {based['sponsored_videos']} videos; negative share: sponsored "
            f"{_pct(split(overall, group='sponsored'))}, organic "
            f"{_pct(split(overall, group='organic'))}",
            file=out,
        )
    else:
        print(
            "Sponsored   : none found by the sponsorship rules (FR-11), so all is organic",
            file=out,
        )
    topics = t.topics()
    width = max([len("topic"), *(len(name) for name in topics)])
    print(
        f"  {'topic':<{width}}  opinions   pos   neu   neg  audience  reviewers"
        "  English neg  Hindi neg",
        file=out,
    )
    for name in topics:
        part = split(rows, aspect=name)
        line = (
            f"  {name:<{width}}  {part.total:>8}  {part.share('positive'):>4.0%}  "
            f"{part.share('neutral'):>4.0%}  {part.share('negative'):>4.0%}  "
            f"{split(rows, aspect=name, source='comment').total:>8}  "
            f"{split(rows, aspect=name, source='video').total:>9}  "
            f"{_pct(split(rows, aspect=name, language='en')):>11}  "
            f"{_pct(split(rows, aspect=name, language='hindi')):>9}"
        )
        print(line + ("  few" if part.few else ""), file=out)
    flags = t.record["red_flags"]
    listed = ", ".join(
        f"{f['count']} {f['type']} ({'audience' if f['source'] == 'comment' else 'reviewers'})"
        for f in flags
    )
    print(f"Red flags   : {listed or 'none'}", file=out)
    weeks = sorted({w for row in overall if (w := iso_week(row["date"])) is not None})
    shown = [
        f"{week} {_pct(split(overall, source='comment', date=lambda d, w=week: iso_week(d) == w))}"
        for week in weeks[-WEEKS_SHOWN:]
    ]
    if shown:
        print("By week     : audience, negative share: " + " | ".join(shown), file=out)
    print(f"Note        : 'few' means under {FEW} opinions, too few to trust", file=out)
    for note in t.notes:
        print(f"Note        : {note}", file=out)


def run_totals(
    product: str,
    settings: Settings,
    count_totals: Callable[[str, Store], Totals],
    open_store: OpenStore,
    out: TextIO,
    err: TextIO,
) -> int:
    def work(store: Store) -> int:
        try:
            totals = count_totals(product, store)
        except NothingToCountError:
            return _nothing_analysed(product, err)
        print_totals(totals, out)
        return EXIT_OK

    return _with_store(settings, open_store, err, work)


def print_report_result(r: ReportResult, out: TextIO) -> None:
    print(f"Report      : {r.path}", file=out)
    print(
        f"Topic cards : {len(r.cards_new)} new, {len(r.cards_reused)} unchanged (no AI call), "
        f"{len(r.failed)} not available",
        file=out,
    )
    for topic, reason in r.failed.items():
        print(f"Failed      : {topic}: {reason}", file=out)
    for note in r.notes:
        print(f"Note        : {note}", file=out)


def run_report(
    product: str,
    settings: Settings,
    make_builder: Callable[[Settings, Callable[[str], None], Store], ReportBuilding],
    open_store: OpenStore,
    out: TextIO,
    err: TextIO,
) -> int:
    if not _llm_keys_ok(settings, err):
        return EXIT_USAGE

    def progress(line: str) -> None:
        print(line, file=out, flush=True)

    def work(store: Store) -> int:
        try:
            result = make_builder(settings, progress, store).run(product)
        except NothingToCountError:
            return _nothing_analysed(product, err)
        except NoTopicsError:
            return _no_topics(product, err)
        except KeyboardInterrupt:
            print("Stopped. Finished cards are not saved until the report is written.", file=err)
            return EXIT_FAILED
        print_report_result(result, out)
        if result.stopped:
            print(
                f"Error: stopped early, every LLM provider is out: {result.stopped}", file=err)
            print("The report is saved without those cards; run again later.", file=err)
            return EXIT_FAILED
        return EXIT_OK

    return _with_store(settings, open_store, err, work)


class Tee:
    """Writes to the log file and, if there is one, the terminal. Started by Windows Task
    Scheduler there is no terminal, and an old one may not know every letter of a title."""

    def __init__(self, log: TextIO, terminal: TextIO | None) -> None:
        self._log = log
        self._terminal = terminal

    def write(self, text: str) -> int:
        self._log.write(text)
        if self._terminal is not None:
            encoding = getattr(self._terminal, "encoding", None) or "utf-8"
            self._terminal.write(text.encode(encoding, "replace").decode(encoding))
        return len(text)

    def flush(self) -> None:
        self._log.flush()
        if self._terminal is not None:
            self._terminal.flush()


@contextmanager
def _log_file(folder: Path, now: datetime) -> Iterator[TextIO]:
    """A new log in `data/logs`, which also gets every logged warning. It may hold video
    titles, so the clean-up deletes it like other YouTube data."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{now.astimezone():%Y-%m-%dT%H-%M-%S}.log"
    with path.open("a", encoding="utf-8", buffering=1) as log:
        handler = logging.StreamHandler(log)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logging.getLogger().addHandler(handler)
        try:
            yield log
        finally:
            logging.getLogger().removeHandler(handler)


@contextmanager
def _ctrl_c() -> Iterator[Callable[[], bool]]:
    """Tells whether Ctrl+C was pressed. Each step handles it by stopping itself, and without
    this the run would simply go on with the next product."""
    pressed: list[int] = []

    def note(number: int, frame: FrameType | None) -> None:
        pressed.append(number)
        raise KeyboardInterrupt

    before = signal.signal(signal.SIGINT, note)
    try:
        yield lambda: bool(pressed)
    finally:
        signal.signal(signal.SIGINT, before)


def show_due(
    settings: Settings, open_store: OpenStore, today: date, out: TextIO, err: TextIO
) -> int:
    def work(store: Store) -> int:
        due = due_products(store, today)
        for product, _, todo in due:
            print(f"{product.name} ({_window_text(product, today)}): {todo}", file=out)
        if not due:
            print("No watched products, so nothing is due.", file=out)
        return EXIT_OK

    return _with_store(settings, open_store, err, work)


def run_due(
    settings: Settings, steps: Callable[[TextIO, TextIO], Steps], open_store: OpenStore,
    today: date, data_dir: Path, clock: Callable[[], datetime], dump: Dump,
    out: TextIO, err: TextIO,
) -> int:
    def progress(line: str) -> None:
        print(line, file=out, flush=True)

    def do_due(store: Store, interrupted: Callable[[], bool]) -> int:
        due = due_products(store, today)
        if not any(todo for _, _, todo in due):
            progress("Nothing is due today.")
        elif not settings.youtube_api_key:
            print("Error: YOUTUBE_API_KEY is not set. Add it to .env (see .env.example)",
                  file=err)
            return EXIT_USAGE
        elif not _llm_keys_ok(settings, err):
            return EXIT_USAGE
        failed = DailyRun(store, steps(out, err), progress=progress, clock=clock,
                          interrupted=interrupted).run(due, today)
        if interrupted():
            raise KeyboardInterrupt
        if failed:
            print(f"Error: to be tried again: {', '.join(failed)}", file=err)
            return EXIT_FAILED
        return EXIT_OK

    def work(store: Store) -> int:
        with store.run_lock() as mine, _ctrl_c() as interrupted:
            if not mine:
                progress("Another run is still busy, so this one stops here.")
                return EXIT_OK
            progress(f"Clean-up    : {clean_up(store, data_dir, clock())} old items deleted")
            code = do_due(store, interrupted)
            # Also after a failure: what was done is worth keeping, and a failed backup does
            # not undo it, so it does not change the exit code.
            try:
                backup = daily_backup(
                    store, settings.database_url, data_dir / "backups", clock(), dump)
            except (BackupError, DatabaseError) as exc:
                print(f"Error: no backup was made, tried again at the next start: {exc}", file=err)
            else:
                progress(f"Backup      : {backup.path if backup else 'already made today'}")
            return code

    try:
        return _with_store(settings, open_store, err, work)
    except KeyboardInterrupt:
        print("Stopped. The next run goes on from here.", file=err)
        return EXIT_FAILED


def run_schedule(
    args: argparse.Namespace, task: WindowsTask, data_dir: Path, now: datetime,
    out: TextIO, err: TextIO,
) -> int:
    if args.at is not None and args.action != "on":
        print("Error: --at only goes with `schedule on`", file=err)
        return EXIT_USAGE
    try:
        if args.action == "off":
            print(f"Schedule    : {'off' if task.turn_off() else 'was already off'}", file=out)
            return EXIT_OK
        if args.action == "on":
            local = now.astimezone().replace(tzinfo=None)
            task.turn_on(Path.cwd(), args.at or DEFAULT_START, local)
        status = task.status()
    except ScheduleError as exc:
        print(f"Error: {exc}", file=err)
        return EXIT_FAILED
    if status is None:
        print("Schedule    : off. Switch it on with: launch-radar schedule on", file=out)
        return EXIT_OK
    starts = ", ".join(f"{start:%H:%M}" for start in status.starts)
    state = "on" if status.enabled else "disabled in Windows"
    print(f"Schedule    : {state}, every day at {starts}", file=out)
    if status.next_start is not None:
        print(f"Next start  : {status.next_start:%Y-%m-%d %H:%M}", file=out)
    began = f"{status.last_start:%Y-%m-%d %H:%M}, " if status.last_start else ""
    print(f"Last start  : {began}{status.result_text()}", file=out)
    logs = sorted((data_dir / "logs").glob("*.log"))
    if logs:
        print(f"Newest log  : {logs[-1]}", file=out)
    if status.folder != Path.cwd():
        print(f"Note        : it runs in another folder: {status.folder}", file=out)
    return EXIT_OK


def print_db_status(s: DatabaseStatus, out: TextIO) -> None:
    print(f"Database    : {s.address}", file=out)
    if s.version is None:
        print("Version     : no tables yet. Run: launch-radar db upgrade", file=out)
        return
    note = "up to date" if s.up_to_date else (
        f"this code expects {s.latest}. Run: launch-radar db upgrade")
    print(f"Version     : {s.version} ({note})", file=out)
    for table, count in s.rows.items():
        print(f"  {table:<14} {count:>7} rows", file=out)


def print_import_result(r: ImportResult, out: TextIO) -> None:
    c = r.counts
    print(
        f"Imported    : {c.get('runs', 0)} runs, {c.get('video_extractions', 0)} video "
        f"analyses, {c.get('comment_labels', 0)} comment labels, {c.get('topic_maps', 0)} topic "
        f"maps, {c.get('report_cards', 0)} report cards",
        file=out,
    )
    removed = ", ".join(f"{n} {table}" for table, n in r.purged.items() if n)
    print(f"Over 30 days: {removed or 'nothing'} deleted", file=out)
    for path in r.kept:
        print(f"Kept        : the database has something newer than {path}", file=out)
    for line in r.skipped:
        print(f"Skipped     : {line}", file=out)


def run_db(
    action: str, settings: Settings, out: TextIO, err: TextIO, data_dir: Path, now: datetime,
    dump: Dump,
) -> int:
    if not settings.database_url:
        print("Error: DATABASE_URL is not set. Add it to .env (see .env.example)", file=err)
        return EXIT_USAGE
    try:
        engine = connect(settings.database_url)
    except DatabaseError as exc:
        print(f"Error: {exc}", file=err)
        return EXIT_USAGE
    try:
        if action == "import":
            if not data_dir.is_dir():
                print(f"Error: no such folder: {data_dir}", file=err)
                return EXIT_USAGE
            require_up_to_date(engine)
            print_import_result(Importer(Store(engine), data_dir).run(), out)
        if action == "backup":
            require_up_to_date(engine)
            made = make_backup(
                Store(engine), settings.database_url, data_dir / "backups", now, dump)
            print(f"Backup      : {made.path} ({made.size_mb:.1f} MB)", file=out)
            if made.delete_at is not None:
                print(f"Kept until  : {made.delete_at.astimezone():%Y-%m-%d} at most, when its "
                      "oldest YouTube data is due (NFR-07)", file=out)
            return EXIT_OK
        result = upgrade(engine) if action == "upgrade" else status(engine)
    except (BackupError, DatabaseError) as exc:
        print(f"Error: {exc}", file=err)
        return EXIT_FAILED
    finally:
        engine.dispose()
    print_db_status(result, out)
    backups = list_backups(data_dir / "backups")
    last = f"{backups[0].made.astimezone():%Y-%m-%d %H:%M}, {len(backups)} kept" if backups else (
        "none yet. Make one: launch-radar db backup")
    print(f"Last backup : {last}", file=out)
    return EXIT_OK


def run_restore(
    args: argparse.Namespace, settings: Settings, now: datetime, dump: Dump,
    out: TextIO, err: TextIO,
) -> int:
    if args.file is None:
        print("Error: say which backup, e.g. launch-radar db restore data/backups/<name>.dump",
              file=err)
        return EXIT_USAGE
    if not settings.database_url:
        print("Error: DATABASE_URL is not set. Add it to .env (see .env.example)", file=err)
        return EXIT_USAGE

    def progress(line: str) -> None:
        print(line, file=out, flush=True)

    folder = args.data / "backups"
    engine = None
    try:
        backup = check_backup(args.file)
        engine = connect(settings.database_url)
        before = status(engine)
        made = f"{backup.made.astimezone():%Y-%m-%d %H:%M}" if backup.made else "unknown"
        progress(f"Backup from : {made} (tables version {backup.version})")
        progress(f"Replaces    : {before.address}, {sum(before.rows.values())} rows")
        if not args.yes:
            progress("Nothing was changed. Everything saved after the backup would be lost. "
                     "To do it, add --yes")
            return EXIT_OK
        store = Store(engine)
        with store.run_lock() as mine:
            if not mine:
                print("Error: `launch-radar run` is busy. Try again when it is done", file=err)
                return EXIT_FAILED
            if before.rows and not args.no_safety_backup:
                try:
                    require_up_to_date(engine)
                    safety = make_backup(
                        store, settings.database_url, folder, now, dump, spare=args.file)
                except (BackupError, DatabaseError) as exc:
                    print(f"Error: nothing was changed, because the current database could not "
                          f"be backed up first: {exc}. If it is broken, add --no-safety-backup",
                          file=err)
                    return EXIT_FAILED
                progress(f"Safety copy : {safety.path}")
            restore(engine, settings.database_url, backup, folder, now, progress)
        after = status(engine)
    except (BackupError, DatabaseError) as exc:
        print(f"Error: {exc}", file=err)
        return EXIT_FAILED
    finally:
        if engine is not None:
            engine.dispose()
    print_db_status(after, out)
    return EXIT_OK
