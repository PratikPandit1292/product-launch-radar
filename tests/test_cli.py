import io
import json
import logging
import signal
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import Engine

import dbtools
from launch_radar.cli import (
    EXIT_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    Tee,
    build_parser,
    default_collector,
    main,
    print_summary,
)
from launch_radar.collector import RunResult, RunSummary
from launch_radar.comments import CommentSummary, RunComments
from launch_radar.config import Settings
from launch_radar.db import DatabaseError, connect
from launch_radar.db.backup import BackupError
from launch_radar.db.store import OpenStore, Store, open_store
from launch_radar.extract import ExtractSummary, RunVideos
from launch_radar.llm import AllProvidersDownError
from launch_radar.quota import QuotaExceededError
from launch_radar.report import NoTopicsError, ReportResult
from launch_radar.topics import NoTopicNamesError, TopicMap, TopicResult
from launch_radar.totals import NothingToCountError, Totals
from launch_radar.window import WatchedProduct, Window
from launch_radar.windows_task import NEVER_RUN, ScheduleError, TaskStatus, WindowsTask

SECRET = "AIzaSECRET-TEST-KEY-0000000000000000000"


def run_result() -> RunResult:
    summary = RunSummary(
        product="iPhone 17",
        keywords=[],
        started_at="2026-12-14T10:30:00+00:00",
        finished_at="2026-12-14T10:32:00+00:00",
        stage_seconds={"search": 3.0, "transcripts": 117.0},
        counts={
            "videos": 50,
            "quality_full": 31,
            "quality_partial": 17,
            "quality_metadata_only": 2,
            "comments": 3900,
            "transcripts_ok": 33,
            "transcripts_no_captions": 15,
            "transcripts_error": 2,
        },
        quota={"search_calls_used": 4, "units_used": 48},
    )
    return RunResult(summary, [], Path("data/runs/iphone-17/2026-12-14T10-30-00Z.json"))


class FakeCollector:
    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, list[str]]] = []
        self.windows: list[Window | None] = []

    def collect(
        self, product_name: str, keywords: Sequence[str] = (), window: Window | None = None
    ) -> RunResult:
        self.windows.append(window)
        self.calls.append((product_name, list(keywords)))
        if self.error is not None:
            raise self.error
        return run_result()


@contextmanager
def fake_database(settings: Settings) -> Iterator[Store]:
    """A store with no products; nothing else may be asked of it."""

    class Empty(Store):
        def load_product(self, product: str) -> WatchedProduct | None:
            return None

    yield Empty(connect("postgresql://u@127.0.0.1:1/unused"))


def run_cli(
    argv: list[str], collector: FakeCollector, key: str = SECRET
) -> tuple[int, str, str, list[Settings]]:
    """Runs main() with fakes; returns exit code, stdout, stderr and settings passed on."""
    out, err = io.StringIO(), io.StringIO()
    made: list[Settings] = []

    def make(settings: Settings, store: Store) -> FakeCollector:
        made.append(settings)
        return collector

    code = main(
        argv,
        load_settings=lambda: Settings(youtube_api_key=key),
        make_collector=make,
        out=out,
        err=err,
        open_store=fake_database,
    )
    output, errors = out.getvalue(), err.getvalue()
    assert SECRET not in output + errors  # the key is never shown, whatever happens
    return code, output, errors, made


def http_error(status: int, reason: str | None) -> httpx.HTTPStatusError:
    body = {"error": {"errors": [{"reason": reason}]}} if reason else {}
    request = httpx.Request("GET", "https://www.googleapis.com/youtube/v3/search")
    response = httpx.Response(status, json=body, request=request)
    return httpx.HTTPStatusError("refused", request=request, response=response)


# --- parsing ---------------------------------------------------------------


def test_parses_product_and_repeated_keywords() -> None:
    argv = ["collect", "iPhone 17", "-k", "camera", "--keyword", "price"]
    args = build_parser().parse_args(argv)
    assert args.command == "collect"
    assert args.product == "iPhone 17"
    assert args.keywords == ["camera", "price"]


def test_command_is_required() -> None:
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args([])
    assert exit_info.value.code == 2


# --- success ---------------------------------------------------------------


def test_success_prints_summary_and_exits_0() -> None:
    collector = FakeCollector()
    code, output, errors, made = run_cli(["collect", "  iPhone   17 ", "-k", "camera"], collector)
    assert code == EXIT_OK
    assert collector.calls == [("iPhone 17", ["camera"])]
    assert made[0].youtube_api_key == SECRET
    assert "iphone-17" in output
    assert "Took        : 120 s" in output
    assert "4 searches, 48 units" in output
    assert "50 (full 31, partial 17, metadata only 2)" in output
    assert "ok 33, no captions 15, blocked 0, error 2" in output
    assert errors == ""


# --- usage errors (exit 2) -------------------------------------------------


def test_a_monitoring_run_says_what_is_new() -> None:
    result = run_result()
    result.summary.counts.update(
        monitoring_run=1, videos_new=3, videos_refreshed=15, videos_tried_again=2)
    out = io.StringIO()
    print_summary(result, out)
    assert "Since before: 3 new videos, 15 with new comments, 2 tried again" in out.getvalue()
    assert "Since before" not in run_cli(["collect", "iPhone 17"], FakeCollector())[1]


def test_missing_key_exits_2_without_running() -> None:
    collector = FakeCollector()
    code, _, errors, made = run_cli(["collect", "iPhone 17"], collector, key="")
    assert code == EXIT_USAGE
    assert "YOUTUBE_API_KEY is not set" in errors
    assert made == []


def test_empty_product_exits_2_without_running() -> None:
    code, _, errors, made = run_cli(["collect", "   "], FakeCollector())
    assert code == EXIT_USAGE
    assert "product name cannot be empty" in errors
    assert made == []


# --- run failures (exit 1) -------------------------------------------------


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (QuotaExceededError("Need 5 search calls but only 3 of 80 remain"), "not enough quota"),
        (http_error(400, "keyInvalid"), "YouTube refused the request (HTTP 400: keyInvalid)"),
        (http_error(403, "quotaExceeded"), "(HTTP 403: quotaExceeded)"),
        (http_error(500, None), "(HTTP 500: Internal Server Error)"),
        (httpx.ConnectError("no internet"), "could not reach YouTube (ConnectError)"),
        (KeyboardInterrupt(), "Stopped. Everything fetched so far is in the cache."),
    ],
    ids=["quota", "bad-key", "youtube-quota", "server-error", "offline", "ctrl-c"],
)
def test_failures_print_one_line_and_exit_1(error: BaseException, message: str) -> None:
    code, output, errors, _ = run_cli(["collect", "iPhone 17"], FakeCollector(error))
    assert code == EXIT_FAILED
    assert message in errors
    assert errors.count("\n") == 1  # one line, no traceback
    assert output == ""


def test_unexpected_errors_are_not_hidden() -> None:
    with pytest.raises(RuntimeError):
        run_cli(["collect", "iPhone 17"], FakeCollector(RuntimeError("bug")))


# --- collect and the database ------------------------------------------------


def collect_with(database_url: str, collector: FakeCollector) -> tuple[int, str]:
    """`collect` with the real `open_store()`; returns the exit code and the errors."""
    err = io.StringIO()
    code = main(
        ["collect", "iPhone 17"],
        load_settings=lambda: Settings(youtube_api_key=SECRET, database_url=database_url),
        make_collector=lambda s, store: collector,
        out=io.StringIO(),
        err=err,
    )
    return code, err.getvalue()


@pytest.mark.parametrize(
    ("url", "code", "message"),
    [
        ("", EXIT_USAGE, "DATABASE_URL is not set"),
        ("mysql://u:s3cret@localhost/x", EXIT_USAGE, "DATABASE_URL must look like"),
        ("postgresql://u:s3cret@127.0.0.1:1/x", EXIT_FAILED, "cannot connect"),
    ],
    ids=["missing", "wrong", "down"],
)
def test_collect_checks_the_database_before_it_starts(url: str, code: int, message: str) -> None:
    collector = FakeCollector()
    got, errors = collect_with(url, collector)
    assert got == code and message in errors and "s3cret" not in errors
    assert errors.count("\n") == 1 and collector.calls == []


def test_collect_refuses_old_tables(empty_db: Engine) -> None:
    collector = FakeCollector()
    code, errors = collect_with(dbtools.test_database_url(), collector)
    assert code == EXIT_FAILED and "launch-radar db upgrade" in errors
    assert collector.calls == []


def test_collect_says_how_to_save_a_run_the_database_missed() -> None:
    code, _, errors, _ = run_cli(
        ["collect", "iPhone 17"], FakeCollector(DatabaseError("the save was refused")))
    assert code == EXIT_FAILED
    assert "Error: the save was refused" in errors and "launch-radar db import" in errors


def test_open_store_gives_a_working_store(built_db: Engine) -> None:
    with open_store(Settings(database_url=dbtools.test_database_url())) as store:
        assert store.load_run("Phone X") is None


# --- watch, and collecting only inside the 28 days (FR-01, FR-21) --------------------


class WatchCli:
    """`watch` and `collect` on the test database, on a chosen day."""

    def __init__(self, engine: Engine) -> None:
        self.store = Store(engine)
        self.collector = FakeCollector()

    def __call__(self, day: str, *argv: str) -> tuple[int, str, str]:
        @contextmanager
        def opened(settings: Settings) -> Iterator[Store]:
            yield self.store

        out, err = io.StringIO(), io.StringIO()
        code = main(list(argv), load_settings=lambda: Settings(youtube_api_key=SECRET),
                    make_collector=lambda s, store: self.collector, open_store=opened,
                    today=lambda: date.fromisoformat(day), out=out, err=err)
        return code, out.getvalue(), err.getvalue()


@pytest.fixture
def watch_cli(built_db: Engine) -> WatchCli:
    return WatchCli(built_db)


def test_watch_saves_the_window_and_lists_the_products(watch_cli: WatchCli) -> None:
    code, out, _ = watch_cli("2027-01-10", "watch")
    assert code == EXIT_OK and "No products yet" in out
    code, out, err = watch_cli("2027-01-17", "watch", " Phone  X ", "--launch", "2027-01-15",
                               "-k", "camera", "-k", " ")
    assert (code, err) == (EXIT_OK, "")
    assert out.splitlines() == ["Watching    : Phone X",
                                "Window      : 2027-01-15 to 2027-02-11, day 3 of 28",
                                "Keywords    : camera"]
    watch_cli("2027-01-17", "watch", "Phone Y", "--launch", "2027-03-01")
    _, out, _ = watch_cli("2027-02-12", "watch")
    assert out.splitlines() == ["Phone X: 2027-01-15 to 2027-02-11, finished",
                                "Phone Y: 2027-03-01 to 2027-03-28, not started yet"]


def test_a_new_launch_date_keeps_the_keywords(watch_cli: WatchCli) -> None:
    watch_cli("2027-01-10", "watch", "Phone X", "--launch", "2027-01-15", "-k", "camera")
    _, out, _ = watch_cli("2027-01-10", "watch", "phone x", "--launch", "2027-01-20")
    assert "Watching    : Phone X" in out and "2027-01-20 to 2027-02-16" in out
    assert "Keywords    : camera" in out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["watch", "Phone X"], "a launch date is needed"),
        (["watch", "Phone X", "--launch", "2026-12-01"], "already ended on 2026-12-28"),
        (["watch", "--launch", "2027-01-15"], "say which product"),
        (["watch", " ", "--launch", "2027-01-15"], "product name cannot be empty"),
    ],
)
def test_watch_usage_errors(argv: list[str], message: str) -> None:
    err = io.StringIO()
    code = main(argv, load_settings=Settings, open_store=fake_database, out=io.StringIO(),
                err=err, today=lambda: date(2027, 1, 10))
    assert code == EXIT_USAGE and message in err.getvalue()


def test_watch_needs_a_real_date(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        build_parser().parse_args(["watch", "Phone X", "--launch", "15/01/2027"])
    assert stopped.value.code == EXIT_USAGE
    assert "'15/01/2027' is not a date like 2027-01-15" in capsys.readouterr().err


def test_collect_runs_only_inside_the_window(watch_cli: WatchCli) -> None:
    watch_cli("2027-01-10", "watch", "Phone X", "--launch", "2027-01-15", "-k", "camera")

    code, out, _ = watch_cli("2027-01-14", "collect", "Phone X")
    assert code == EXIT_OK and "starts on its launch date, 2027-01-15" in out
    assert watch_cli.collector.calls == []

    for day in ("2027-01-15", "2027-02-11"):  # the first and the last day
        assert watch_cli(day, "collect", "Phone X")[0] == EXIT_OK
    watch_cli("2027-02-11", "collect", "Phone X", "-k", "price")
    assert watch_cli.collector.calls == [
        ("Phone X", ["camera"]), ("Phone X", ["camera"]), ("Phone X", ["price"])]

    for _ in range(2):  # the second time it is already completed
        code, out, _ = watch_cli("2027-02-12", "collect", "Phone X")
        assert code == EXIT_OK and "the 28 days of Phone X ended on 2027-02-11" in out
    assert watch_cli.collector.windows == [Window.from_launch(date(2027, 1, 15))] * 3
    saved = watch_cli.store.load_product("Phone X")
    assert saved is not None and saved.completed


def test_history_lists_every_run(watch_cli: WatchCli) -> None:
    code, _, err = watch_cli("2027-01-15", "history", "Phone X")
    assert code == EXIT_USAGE and 'launch-radar collect "Phone X"' in err
    at = datetime(2027, 1, 15, 9, 0, tzinfo=UTC)
    store = watch_cli.store
    for hour in range(3):
        store.start_run("Phone X", at + timedelta(hours=hour), search_calls=5, units=51)
    store.save_run({"summary": {
        "product": "Phone X", "started_at": at.isoformat(), "counts": {"videos": 2, "comments": 9},
        "quota": {"search_calls_used": 4, "units_used": 3}}, "videos": []})
    store.fail_run("Phone X", at + timedelta(hours=1), at + timedelta(hours=2), "no connection",
                   search_calls=1, units=0)
    code, out, _ = watch_cli("2027-01-15", "history", "Phone X")
    assert code == EXIT_OK
    killed, failed, ok = out.splitlines()
    assert ok.startswith(at.astimezone().strftime("%Y-%m-%d %H:%M"))
    assert ok.endswith("ok      2 videos, 9 comments, 4 searches, 3 units")
    assert failed.endswith("failed  no connection (1 searches, 0 units)")
    assert "not finished" in killed and "(up to 5 searches, 51 units)" in killed


def test_the_collector_starts_with_what_today_already_used(
    built_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # the real collector cleans up data/ in the current folder
    store = Store(built_db)
    store.start_run("Phone X", datetime.now(UTC), search_calls=78, units=51)
    collector = default_collector(Settings(youtube_api_key=SECRET), store)
    with pytest.raises(QuotaExceededError, match="only 2 of 80 remain today"):
        collector.collect("Phone Y")
    assert store.load_history("Phone Y")[0].status == "failed"


# --- python -m launch_radar ------------------------------------------------


def test_python_dash_m_shows_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "launch_radar", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "collect" in result.stdout


# --- extract -----------------------------------------------------------------------


class FakeRunner:
    def __init__(self, stopped: str = "", error: BaseException | None = None) -> None:
        self.stopped = stopped
        self.error = error
        self.calls: list[tuple[RunVideos, int | None, list[str], bool]] = []

    def run(
        self,
        run_videos: RunVideos,
        *,
        limit: int | None = None,
        video_ids: Sequence[str] = (),
        redo: bool = False,
    ) -> ExtractSummary:
        self.calls.append((run_videos, limit, list(video_ids), redo))
        if self.error is not None:
            raise self.error
        return ExtractSummary(
            product=run_videos.product,
            run_path=run_videos.run_path,
            counts={
                "videos_ok": 2,
                "videos_partial": 1,
                "videos_already_done": 4,
                "no_transcript": 5,
                "not_in_run_file": 1,
                "pieces_ok": 7,
                "pieces_failed": 1,
                "quotes_checked": 50,
                "quotes_real": 48,
            },
            pieces_by_model={"gemini:gemini-3.5-flash-lite": 6, "groq:openai/gpt-oss-120b": 1},
            failed=["vid00000003 part 2: answer did not fit the form"],
            stopped=self.stopped,
            seconds=42.4,
        )


SAVED_RUN: dict[str, Any] = {
    "summary": {"product": "Phone X", "started_at": "2026-12-24T10:00:00+00:00"}, "videos": []
}


def database_with(run: dict[str, Any] | None) -> OpenStore:
    """A database that only knows this newest run (None: no run yet)."""

    class OneRun(Store):
        def load_run(self, product: str) -> dict[str, Any] | None:
            return run

    @contextmanager
    def opened(settings: Settings) -> Iterator[Store]:
        yield OneRun(connect("postgresql://u@127.0.0.1:1/unused"))

    return opened


def write_run_file(runs_dir: Path, body: str | None = None) -> Path:
    folder = runs_dir / "phone-x"
    folder.mkdir(parents=True)
    path = folder / "2026-12-24T10-00-00Z.json"
    record = {"summary": {"product": "Phone X"}, "videos": []}
    path.write_text(body if body is not None else json.dumps(record), encoding="utf-8")
    return path


def run_extract_cli(
    argv: list[str],
    runner: FakeRunner,
    runs_dir: Path,
    settings: Settings | None = None,
    saved: dict[str, Any] | None = SAVED_RUN,
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        argv,
        load_settings=lambda: settings or Settings(gemini_api_key=SECRET, groq_api_key=SECRET),
        make_collector=lambda s, store: FakeCollector(),
        out=out,
        err=err,
        make_runner=lambda s, progress, store: runner,
        runs_dir=runs_dir,
        open_store=database_with(saved),
    )
    output, errors = out.getvalue(), err.getvalue()
    assert SECRET not in output + errors
    return code, output, errors


def test_extract_parses_its_options() -> None:
    args = build_parser().parse_args(
        ["extract", "Phone X", "--limit", "3", "--video", "a", "--video", "b", "--redo"]
    )
    assert (args.command, args.limit, args.video_ids, args.redo) == (
        "extract", 3, ["a", "b"], True
    )
    with pytest.raises(SystemExit):
        build_parser().parse_args(["extract", "Phone X", "--limit", "0"])


def test_extract_success_uses_the_newest_run_and_prints_summary(tmp_path: Path) -> None:
    path = tmp_path / "phone-x" / "2026-12-24T10-00-00Z.json"  # from the start time
    runner = FakeRunner()
    code, out, err = run_extract_cli(
        ["extract", "  Phone   X ", "--limit", "2", "--video", "v1", "--redo"], runner, tmp_path
    )
    assert code == EXIT_OK
    assert err == ""
    run_videos, limit, video_ids, redo = runner.calls[0]
    assert (run_videos.run_path, limit, video_ids, redo) == (path, 2, ["v1"], True)
    assert "Videos      : 3 extracted (ok 2, partial 1, failed 0), 4 already done" in out
    assert "5 without transcript, 0 in another language, 1 not in the run file" in out
    assert "gemini:gemini-3.5-flash-lite 6, groq:openai/gpt-oss-120b 1" in out
    assert "Quotes real : 48 of 50" in out
    assert "Failed      : vid00000003 part 2" in out


def test_extract_with_an_explicit_run_file(tmp_path: Path) -> None:
    path = write_run_file(tmp_path / "elsewhere")
    runner = FakeRunner()
    code, _, _ = run_extract_cli(["extract", "Phone X", "--run", str(path)], runner, tmp_path)
    assert code == EXIT_OK
    assert runner.calls[0][0].run_path == path


def test_extract_needs_a_key(tmp_path: Path) -> None:
    runner = FakeRunner()
    code, _, err = run_extract_cli(["extract", "Phone X"], runner, tmp_path, Settings())
    assert code == EXIT_USAGE
    assert "GEMINI_API_KEY and/or GROQ_API_KEY" in err
    assert runner.calls == []


def test_extract_warns_when_only_the_backup_is_set(tmp_path: Path) -> None:
    code, _, err = run_extract_cli(
        ["extract", "Phone X"], FakeRunner(), tmp_path, Settings(groq_api_key=SECRET)
    )
    assert code == EXIT_OK
    assert "only the backup (Groq) is used" in err


def test_extract_without_a_run_exits_2(tmp_path: Path) -> None:
    write_run_file(tmp_path)  # a file alone is not enough: the run comes from the database
    code, _, err = run_extract_cli(["extract", "Phone X"], FakeRunner(), tmp_path, saved=None)
    assert code == EXIT_USAGE
    assert 'launch-radar collect "Phone X"' in err
    code, _, err = run_extract_cli(
        ["extract", "Phone X", "--run", str(tmp_path / "nope.json")], FakeRunner(), tmp_path
    )
    assert code == EXIT_USAGE
    assert "nope.json" in err


def test_extract_with_a_broken_run_exits_1(tmp_path: Path) -> None:
    path = write_run_file(tmp_path, body="{broken")
    code, _, err = run_extract_cli(
        ["extract", "Phone X", "--run", str(path)], FakeRunner(), tmp_path)
    assert code == EXIT_FAILED
    assert "not a readable run file" in err
    code, _, err = run_extract_cli(
        ["extract", "Phone X"], FakeRunner(), tmp_path, saved={"summary": {}})
    assert code == EXIT_FAILED
    assert "not a readable run" in err


@pytest.mark.parametrize("command", ["extract", "comments"])
def test_analysis_checks_the_database_before_any_llm_call(command: str) -> None:
    def never(*args: object) -> FakeRunner:
        raise AssertionError("the run must not start")

    for url, expected, message in (
        ("", EXIT_USAGE, "DATABASE_URL is not set"),
        ("postgresql://u:s3cret@127.0.0.1:1/x", EXIT_FAILED, "cannot connect"),
    ):
        err = io.StringIO()
        code = main([command, "Phone X"], out=io.StringIO(), err=err, make_runner=never,
                    load_settings=lambda u=url: Settings(  # type: ignore[misc]
                        gemini_api_key=SECRET, groq_api_key=SECRET, database_url=u))
        errors = err.getvalue()
        assert code == expected and message in errors
        assert errors.count("\n") == 1 and "s3cret" not in errors


def test_a_database_lost_halfway_exits_1_and_says_how_to_go_on(tmp_path: Path) -> None:
    lost = DatabaseError("cannot connect")
    for code, out, err in (
        run_extract_cli(["extract", "Phone X"], FakeRunner(error=lost), tmp_path),
        run_comments_cli(["comments", "Phone X"], FakeCommentRunner(error=lost), tmp_path),
    ):
        assert (code, out) == (EXIT_FAILED, "")
        assert "Error: cannot connect" in err
        assert "Finished videos are saved; run again to continue." in err


def test_extract_stopped_early_exits_1(tmp_path: Path) -> None:
    code, out, err = run_extract_cli(
        ["extract", "Phone X"], FakeRunner(stopped="gemini: used up; groq: used up"), tmp_path
    )
    assert code == EXIT_FAILED
    assert "Quotes real" in out  # the summary is still printed
    assert "every LLM provider is out: gemini: used up; groq: used up" in err


def test_extract_ctrl_c_exits_1(tmp_path: Path) -> None:
    code, _, err = run_extract_cli(
        ["extract", "Phone X"], FakeRunner(error=KeyboardInterrupt()), tmp_path
    )
    assert code == EXIT_FAILED
    assert "run again to continue" in err


def test_extract_progress_lines_go_to_stdout(tmp_path: Path) -> None:
    out = io.StringIO()

    class Talking(FakeRunner):
        def __init__(self, progress: Callable[[str], None]) -> None:
            super().__init__()
            progress("[1/1] en vid00000001: ok")

    code = main(
        ["extract", "Phone X"],
        load_settings=lambda: Settings(gemini_api_key=SECRET),
        out=out,
        err=io.StringIO(),
        make_runner=lambda s, progress, store: Talking(progress),
        runs_dir=tmp_path,
        open_store=database_with(SAVED_RUN),
    )
    assert code == EXIT_OK
    assert out.getvalue().startswith("[1/1] en vid00000001: ok\n")


# --- comments ----------------------------------------------------------------------


class FakeCommentRunner:
    def __init__(self, stopped: str = "", error: BaseException | None = None) -> None:
        self.stopped = stopped
        self.error = error
        self.calls: list[tuple[RunComments, int | None, bool]] = []

    def run(
        self, source: RunComments, *, limit: int | None = None, redo: bool = False
    ) -> CommentSummary:
        self.calls.append((source, limit, redo))
        if self.error is not None:
            raise self.error
        return CommentSummary(
            product=source.product,
            run_path=source.run_path,
            counts={
                "prep_kept": 120,
                "prep_lang_other": 7,
                "prep_duplicates_removed": 3,
                "videos_ok": 2,
                "videos_already_done": 1,
                "comments_ok": 98,
                "comments_failed": 2,
                "comments_already_done": 20,
                "sentiment_positive": 60,
                "sentiment_neutral": 30,
                "sentiment_negative": 8,
                "red_flags": 1,
                "batches_ok": 3,
                "batches_failed": 1,
            },
            batches_by_model={"gemini:gemini-3.5-flash-lite": 3},
            failed=["vid00000002 (2 comments): answer did not fit the form"],
            stopped=self.stopped,
            seconds=31.0,
        )


def run_comments_cli(
    argv: list[str], runner: FakeCommentRunner, runs_dir: Path,
    settings: Settings | None = None, saved: dict[str, Any] | None = SAVED_RUN,
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        argv,
        load_settings=lambda: settings or Settings(gemini_api_key=SECRET),
        out=out,
        err=err,
        runs_dir=runs_dir,
        open_store=database_with(saved),
        make_comment_runner=lambda s, progress, store: runner,
    )
    output, errors = out.getvalue(), err.getvalue()
    assert SECRET not in output + errors
    return code, output, errors


def test_comments_success_prints_summary(tmp_path: Path) -> None:
    path = tmp_path / "phone-x" / "2026-12-24T10-00-00Z.json"  # from the start time
    runner = FakeCommentRunner()
    code, out, err = run_comments_cli(
        ["comments", "Phone X", "--limit", "2", "--redo"], runner, tmp_path
    )
    assert (code, err) == (EXIT_OK, "")
    source, limit, redo = runner.calls[0]
    assert (source.run_path, source.product, limit, redo) == (path, "Phone X", 2, True)
    assert "Prepared    : 120 comments to label (7 in other languages and 3 copies left out)" in out
    assert "Videos      : 2 labelled (ok 2, partial 0, failed 0), 1 already done" in out
    assert "Comments    : 98 labelled, 2 failed, 20 already done" in out
    assert "positive 60, neutral 30, negative 8, red flags 1" in out
    assert "Batches     : ok 3, failed 1 (by model: gemini:gemini-3.5-flash-lite 3)" in out
    assert "Failed      : vid00000002 (2 comments)" in out


def test_comments_usage_errors(tmp_path: Path) -> None:
    code, _, err = run_comments_cli(
        ["comments", "Phone X"], FakeCommentRunner(), tmp_path, saved=None)
    assert code == EXIT_USAGE
    assert 'launch-radar collect "Phone X"' in err
    code, _, err = run_comments_cli(
        ["comments", "Phone X"], FakeCommentRunner(), tmp_path, Settings()
    )
    assert code == EXIT_USAGE
    assert "no LLM key" in err


def test_comments_failures_exit_1(tmp_path: Path) -> None:
    path = write_run_file(tmp_path, body="{")
    code, _, err = run_comments_cli(
        ["comments", "Phone X", "--run", str(path)], FakeCommentRunner(), tmp_path)
    assert code == EXIT_FAILED
    assert "not a readable run file" in err

    code, out, err = run_comments_cli(
        ["comments", "Phone X"], FakeCommentRunner(stopped="all used up"), tmp_path
    )
    assert code == EXIT_FAILED
    assert "Sentiment" in out
    assert "every LLM provider is out: all used up" in err

    code, _, err = run_comments_cli(
        ["comments", "Phone X"], FakeCommentRunner(error=KeyboardInterrupt()), tmp_path
    )
    assert code == EXIT_FAILED
    assert "run again to continue" in err


def test_comments_progress_goes_to_stdout(tmp_path: Path) -> None:
    out = io.StringIO()

    class Talking(FakeCommentRunner):
        def __init__(self, progress: Callable[[str], None]) -> None:
            super().__init__()
            progress("[1/1] v1: ok")

    code = main(
        ["comments", "Phone X"],
        load_settings=lambda: Settings(groq_api_key=SECRET),
        out=out,
        err=io.StringIO(),
        runs_dir=tmp_path,
        open_store=database_with(SAVED_RUN),
        make_comment_runner=lambda s, progress, store: Talking(progress),
    )
    assert code == EXIT_OK
    assert out.getvalue().startswith("[1/1] v1: ok\n")


# --- topics ----------------------------------------------------------------------------


class FakeTopicMerger:
    def __init__(self, error: BaseException | None = None, model: str = "gemini:m") -> None:
        self.error = error
        self.model = model
        self.calls: list[tuple[str, bool]] = []

    def run(self, product: str, *, fresh: bool = False) -> TopicResult:
        self.calls.append((product, fresh))
        if self.error is not None:
            raise self.error
        topic_map = TopicMap(
            product=product,
            topics={"mileage": ["mileage", "fuel efficiency", "old name"], "design": ["looks"]},
            other=["car"],
            model=self.model,
            prompt_version="t1",
            created_at="2026-12-30T09:00:00+00:00",
            updated_at="2026-12-30T09:00:00+00:00",
        )
        counts = Counter({"mileage": 7, "fuel efficiency": 3, "looks": 12, "car": 2})
        notes = ["forgotten by the LLM, put in 'other': 'car'"]
        return TopicResult(
            product, topic_map, counts, 4, self.model, notes
        )


def run_topics_cli(
    argv: list[str], merger: FakeTopicMerger, settings: Settings | None = None
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        argv,
        load_settings=lambda: settings or Settings(gemini_api_key=SECRET),
        out=out,
        err=err,
        make_topic_merger=lambda s, store: merger,
        open_store=fake_database,
    )
    output, errors = out.getvalue(), err.getvalue()
    assert SECRET not in output + errors
    return code, output, errors


def test_topics_prints_the_grouping() -> None:
    merger = FakeTopicMerger()
    code, out, err = run_topics_cli(["topics", " Phone  X ", "--fresh"], merger)
    assert (code, err) == (EXIT_OK, "")
    assert merger.calls == [("Phone X", True)]
    lines = out.splitlines()
    assert lines[0] == "Names       : 4 different (24 uses), 4 new, grouped by gemini:m"
    assert lines[1] == "Topics      : 2 standard topics, plus 'other'"
    assert lines[2:5] == [
        "  design     12  looks 12",
        "  mileage    10  mileage 7, fuel efficiency 3",  # unused "old name" not shown
        "  other       2  car 2",
    ]
    assert lines[5] == "Note        : forgotten by the LLM, put in 'other': 'car'"


def test_topics_without_new_names_says_nothing_was_sent() -> None:
    code, out, _ = run_topics_cli(["topics", "Phone X"], FakeTopicMerger(model=""))
    assert code == EXIT_OK
    assert "nothing new, so nothing was sent to the LLM" in out


def test_topics_usage_errors() -> None:
    merger = FakeTopicMerger()
    code, _, err = run_topics_cli(["topics", "Phone X"], merger, Settings())
    assert code == EXIT_USAGE
    assert "no LLM key" in err
    assert merger.calls == []
    code, _, err = run_topics_cli(
        ["topics", "Phone X"], FakeTopicMerger(error=NoTopicNamesError("none"))
    )
    assert code == EXIT_USAGE
    assert 'launch-radar extract "Phone X"' in err


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (AllProvidersDownError("gemini: used up"), "could not group the topics: gemini: used up"),
        (DatabaseError("cannot connect"), "Error: cannot connect"),
        (KeyboardInterrupt(), "saved topics were not changed"),
    ],
)
def test_topics_failures_exit_1(error: BaseException, message: str) -> None:
    code, _, err = run_topics_cli(["topics", "Phone X"], FakeTopicMerger(error=error))
    assert code == EXIT_FAILED
    assert message in err


def test_topics_warns_when_only_the_backup_key_is_set() -> None:
    code, _, err = run_topics_cli(
        ["topics", "Phone X"], FakeTopicMerger(), Settings(groq_api_key=SECRET)
    )
    assert code == EXIT_OK
    assert "only the backup (Groq) is used" in err


def saved_topics(**topics: list[str]) -> TopicMap:
    return TopicMap("Phone X", topics, ["car"], "gemini:m", "t1",
                    "2026-12-30T09:00:00+00:00", "2026-12-30T09:00:00+00:00")


def run_move_cli(argv: list[str], topic_map: TopicMap | None) -> tuple[int, str, str, list[Any]]:
    """`topics` with no LLM key, on a database that holds `topic_map`."""
    saves: list[Any] = []

    class OneMap(Store):
        def load_topic_map(self, product: str) -> dict[str, Any] | None:
            return None if topic_map is None else topic_map.to_record()

        def save_topic_map(self, record: dict[str, Any]) -> None:
            saves.append(record)

    @contextmanager
    def opened(settings: Settings) -> Iterator[Store]:
        yield OneMap(connect("postgresql://u@127.0.0.1:1/unused"))

    def never(*args: object) -> FakeTopicMerger:
        raise AssertionError("--move must not use the LLM")

    out, err = io.StringIO(), io.StringIO()
    code = main(["topics", "Phone X", *argv], load_settings=Settings, out=out, err=err,
                make_topic_merger=never, open_store=opened)
    return code, out.getvalue(), err.getvalue(), saves


def test_topics_move_changes_the_saved_topics_without_an_llm_key() -> None:
    before = saved_topics(mileage=["mileage", "looks"], design=["design"])
    code, out, err, saves = run_move_cli(
        ["--move", "Looks", "design", "--move", "car", "design"], before)
    assert (code, err) == (EXIT_OK, "")
    assert out.splitlines() == [
        "Topics      : 'looks' moved from 'mileage' to 'design'",
        "Topics      : 'car' moved from 'other' to 'design'",
        'Next        : launch-radar report "Phone X" uses the new topics',
    ]
    (record,) = saves
    assert record["topics"] == [{"name": "mileage", "members": ["mileage"]},
                                {"name": "design", "members": ["design", "looks", "car"]}]
    assert record["other"] == []


def test_topics_move_errors_change_nothing() -> None:
    topics = saved_topics(mileage=["mileage"])
    code, _, err, saves = run_move_cli(["--move", "mileage", "engine"], topics)
    assert (code, saves) == (EXIT_FAILED, [])
    assert "no standard topic 'engine'; choose from: mileage, other. Nothing was changed." in err
    code, _, err, saves = run_move_cli(["--move", "mileage", "other"], None)
    assert (code, saves) == (EXIT_USAGE, [])
    assert 'no topics yet. Run: launch-radar topics "Phone X"' in err
    with pytest.raises(SystemExit) as stopped:  # regrouping would undo the move
        run_move_cli(["--fresh", "--move", "mileage", "other"], topics)
    assert stopped.value.code == EXIT_USAGE


def test_topics_move_with_the_real_database(built_db: Engine) -> None:
    store = Store(built_db)
    store.save_topic_map(saved_topics(mileage=["mileage", "looks"], design=["design"]).to_record())

    @contextmanager
    def opened(settings: Settings) -> Iterator[Store]:
        yield store

    code = main(["topics", "Phone X", "--move", "looks", "design"], load_settings=Settings,
                out=io.StringIO(), err=io.StringIO(), open_store=opened)
    saved = store.load_topic_map("Phone X")
    assert code == EXIT_OK and saved is not None
    assert saved["topics"][1] == {"name": "design", "members": ["design", "looks"]}


@pytest.mark.parametrize("command", ["topics", "totals", "report"])
def test_reading_commands_need_a_database(command: str) -> None:
    def never(*args: object) -> Any:
        raise AssertionError("nothing may start")

    for url, expected, message in (
        ("", EXIT_USAGE, "DATABASE_URL is not set"),
        ("postgresql://u:s3cret@127.0.0.1:1/x", EXIT_FAILED, "cannot connect"),
    ):
        err = io.StringIO()
        code = main([command, "Phone X"], out=io.StringIO(), err=err, make_topic_merger=never,
                    count_totals=never, make_report_builder=never,
                    load_settings=lambda u=url: Settings(  # type: ignore[misc]
                        gemini_api_key=SECRET, groq_api_key=SECRET, database_url=u))
        errors = err.getvalue()
        assert code == expected and message in errors
        assert errors.count("\n") == 1 and "s3cret" not in errors


# --- totals ----------------------------------------------------------------------------


def score(aspect: str | None, source: str, language: str, pos: int, neu: int, neg: int,
          *, day: str | None = "2026-10-14", group: str = "organic") -> dict[str, object]:
    row: dict[str, object] = {"date": day}
    if aspect is not None:
        row["aspect"] = aspect
    return row | {"language": language, "source": source, "group": group,
                  "positive": pos, "neutral": neu, "negative": neg}


def a_totals(sponsored: int = 0, flags: bool = True) -> Totals:
    record = {
        "based_on": {"videos": 2, "comments": 40, "videos_with_comments": 3,
                     "sponsored_videos": sponsored, "no_date": 0},
        "aspect_scores": [
            score("mileage", "comment", "en", 2, 2, 10),
            score("mileage", "comment", "hinglish", 1, 0, 9),
            score("mileage", "video", "en", 0, 0, 1),
            score("design", "comment", "en", 3, 0, 0),
            score("other", "comment", "en", 0, 1, 0),
        ],
        "overall_scores": [
            score(None, "comment", "en", 10, 10, 5, day="2026-10-05"),
            score(None, "comment", "hi", 5, 5, 5, day="2026-10-14", group="sponsored"),
            score(None, "video", "en", 1, 0, 1, day=None),
        ],
        "red_flags": [{"source": "comment", "type": "defect", "count": 2}] if flags else [],
    }
    return Totals("Phone X", record, ["a note"])


def run_totals_cli(count: Callable[[str, Store], Totals]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(["totals", "Phone X"], load_settings=Settings, out=out, err=err,
                count_totals=count, open_store=fake_database)
    return code, out.getvalue(), err.getvalue()


def test_totals_prints_the_table() -> None:
    asked: list[str] = []

    def count(product: str, store: Store) -> Totals:
        asked.append(product)
        return a_totals()

    code, out, err = run_totals_cli(count)
    assert (code, err, asked) == (EXIT_OK, "", ["Phone X"])  # no LLM key needed
    lines = out.splitlines()
    assert lines[0] == "Based on    : 40 comments under 3 videos, 2 video reviews"
    assert lines[1] == "Audience    : 38% positive, 38% neutral, 25% negative (40)"
    assert lines[2] == "Reviewers   : 1 positive, 0 neutral, 1 negative"
    assert "Sponsored   : none found by the sponsorship rules (FR-11)" in lines[3]
    assert lines[4].split() == ["topic", "opinions", "pos", "neu", "neg", "audience",
                                "reviewers", "English", "neg", "Hindi", "neg"]
    assert lines[5].split() == ["mileage", "25", "12%", "8%", "80%", "24", "1",
                                "73%", "(15)", "90%", "(10)"]
    assert lines[6].split() == ["design", "3", "100%", "0%", "0%", "3", "0", "0%", "(3)",
                                "-", "few"]
    assert lines[7].split()[0] == "other"
    assert lines[8] == "Red flags   : 2 defect (audience)"
    assert lines[9] == ("By week     : audience, negative share: 2026-W41 20% (25) | "
                         "2026-W42 33% (15)")
    assert lines[-1] == "Note        : a note"


def test_totals_shows_sponsored_split_when_found() -> None:
    code, out, _ = run_totals_cli(lambda p, store: a_totals(sponsored=1, flags=False))
    assert code == EXIT_OK
    assert ("Sponsored   : 1 videos; negative share: sponsored 33% (15), "
            "organic 22% (27)") in out
    assert "Red flags   : none" in out


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (NothingToCountError("none"), EXIT_USAGE, 'launch-radar comments "Phone X"'),
        (DatabaseError("cannot connect"), EXIT_FAILED, "Error: cannot connect"),
    ],
)
def test_totals_errors(error: Exception, code: int, message: str) -> None:
    def count(product: str, store: Store) -> Totals:
        raise error

    got, _, err = run_totals_cli(count)
    assert got == code
    assert message in err


# --- report ----------------------------------------------------------------------------


class FakeReportBuilder:
    def __init__(self, progress: Callable[[str], None], error: BaseException | None = None,
                 stopped: str = "") -> None:
        self.progress = progress
        self.error = error
        self.stopped = stopped
        self.calls: list[str] = []

    def run(self, product: str) -> ReportResult:
        self.calls.append(product)
        self.progress("[1/2] mileage: new card (gemini:m)")
        if self.error is not None:
            raise self.error
        return ReportResult(product, Path("data/reports/phone-x/2026-12-30.md"),
                            ["mileage"], ["design"], {"price": "gemini: refused"},
                            self.stopped, ["mileage: dislikes: unknown source IDs dropped: C9"])


def run_report_cli(
    settings: Settings | None = None, error: BaseException | None = None, stopped: str = ""
) -> tuple[int, str, str, list[FakeReportBuilder]]:
    out, err = io.StringIO(), io.StringIO()
    made: list[FakeReportBuilder] = []

    def make(s: Settings, progress: Callable[[str], None], store: Store) -> FakeReportBuilder:
        made.append(FakeReportBuilder(progress, error, stopped))
        return made[-1]

    code = main(["report", "Phone X"],
                load_settings=lambda: settings or Settings(gemini_api_key=SECRET),
                out=out, err=err, make_report_builder=make, open_store=fake_database)
    assert SECRET not in out.getvalue() + err.getvalue()
    return code, out.getvalue(), err.getvalue(), made


def test_report_prints_the_result() -> None:
    code, out, err, made = run_report_cli()
    assert (code, err, made[0].calls) == (EXIT_OK, "", ["Phone X"])
    assert out.splitlines() == [
        "[1/2] mileage: new card (gemini:m)",
        "Report      : " + str(Path("data/reports/phone-x/2026-12-30.md")),
        "Topic cards : 1 new, 1 unchanged (no AI call), 1 not available",
        "Failed      : price: gemini: refused",
        "Note        : mileage: dislikes: unknown source IDs dropped: C9",
    ]


def test_report_stopped_early_exits_1_but_is_saved() -> None:
    code, out, err, _ = run_report_cli(stopped="all used up")
    assert code == EXIT_FAILED
    assert "Report      :" in out
    assert "every LLM provider is out: all used up" in err


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (NothingToCountError("none"), EXIT_USAGE, 'launch-radar comments "Phone X"'),
        (NoTopicsError("none"), EXIT_USAGE, 'launch-radar topics "Phone X"'),
        (DatabaseError("cannot connect"), EXIT_FAILED, "Error: cannot connect"),
        (KeyboardInterrupt(), EXIT_FAILED, "Stopped."),
    ],
)
def test_report_errors(error: BaseException, code: int, message: str) -> None:
    got, _, err, _ = run_report_cli(error=error)
    assert got == code
    assert message in err


def test_report_needs_an_llm_key() -> None:
    code, _, err, made = run_report_cli(settings=Settings())
    assert code == EXIT_USAGE
    assert "no LLM key" in err
    assert made == []


# --- run: everything that is due ---------------------------------------------------


class SavingCollector(FakeCollector):
    """Saves an empty monitoring run, as the real one does, started at the fake time."""

    def __init__(self, store: Store, now: datetime, error: BaseException | None = None) -> None:
        super().__init__(error)
        self.store = store
        self.now = now

    def collect(
        self, product_name: str, keywords: Sequence[str] = (), window: Window | None = None
    ) -> RunResult:
        logging.getLogger("launch_radar.test").warning("a warning about हिन्दी")
        result = super().collect(product_name, keywords, window)
        self.store.save_run({
            "schema": 1, "videos": [], "summary": {
                "product": product_name, "keywords": [], "started_at": self.now.isoformat(),
                "finished_at": self.now.isoformat(), "stage_seconds": {},
                "counts": {"monitoring_run": 1}, "quota": {
                    "search_calls_used": 1, "units_used": 1}}})
        return result


class RunCli:
    """`launch-radar run` against a real test database, with every other part faked."""

    def __init__(self, engine: Engine, data: Path) -> None:
        self.url = engine.url.render_as_string(hide_password=False)
        self.store = Store(engine)
        self.data = data
        self.calls: list[str] = []
        self.error: BaseException | None = None
        self.backup_error = ""
        self.settings = Settings(
            youtube_api_key=SECRET, gemini_api_key=SECRET, database_url=self.url)

    def __call__(self, day: date, *argv: str) -> tuple[int, str]:
        now = datetime(day.year, day.month, day.day, 19).astimezone(UTC)
        out = io.StringIO()

        def note(name: str, thing: Any) -> Any:
            self.calls.append(name)
            return thing

        code = main(
            ["run", *argv], load_settings=lambda: self.settings, out=out, err=out,
            make_collector=lambda s, store: note(
                "collect", SavingCollector(store, now, self.error)),
            make_runner=lambda s, p, store: note("extract", FakeRunner()),
            make_comment_runner=lambda s, p, store: note("comments", FakeCommentRunner()),
            make_topic_merger=lambda s, store: note("topics", FakeTopicMerger()),
            count_totals=lambda p, store: note("totals", a_totals()),
            make_report_builder=lambda s, p, store: note("report", FakeReportBuilder(p)),
            open_store=open_store, today=lambda: day, clock=lambda: now, data_dir=self.data,
            dump=self.dump)
        assert SECRET not in out.getvalue() + self.log()
        return code, out.getvalue()

    def dump(self, url: str, path: Path) -> None:
        if self.backup_error:
            raise BackupError(self.backup_error)
        path.write_text("a backup")

    def backups(self) -> int:
        return len(list(self.data.glob("backups/*.dump")))

    def log(self) -> str:
        return "".join(
            p.read_text(encoding="utf-8") for p in sorted(self.data.glob("logs/*.log")))


@pytest.fixture
def run_due_cli(built_db: Engine, tmp_path: Path) -> RunCli:
    cli = RunCli(built_db, tmp_path / "data")
    cli.store.watch_product("Phone X", Window.from_launch(date(2027, 1, 15)))
    return cli


DAY_7 = date(2027, 1, 21)
ALL_STEPS = ["collect", "extract", "comments", "topics", "totals", "report"]


def test_run_does_everything_once_and_writes_a_log(run_due_cli: RunCli) -> None:
    code, output = run_due_cli(DAY_7)
    assert code == EXIT_OK, output
    assert run_due_cli.calls == ALL_STEPS
    log = run_due_cli.log()
    assert all(line in log for line in output.splitlines())
    assert "a warning about हिन्दी" in log
    assert "--- report: done in" in log

    code, output = run_due_cli(DAY_7)  # the second start of the evening
    assert code == EXIT_OK
    assert "Nothing is due today" in output
    assert run_due_cli.calls == ALL_STEPS


def test_run_makes_one_backup_a_day_after_its_work(run_due_cli: RunCli) -> None:
    _, output = run_due_cli(DAY_7)
    assert output.index("--- report: done") < output.index("Backup      : ")
    assert "already made today" in run_due_cli(DAY_7)[1]
    assert run_due_cli.backups() == 1


def test_a_failed_backup_does_not_undo_the_run(run_due_cli: RunCli) -> None:
    run_due_cli.backup_error = "disk full"
    code, output = run_due_cli(DAY_7)
    assert code == EXIT_OK
    assert "Error: no backup was made, tried again at the next start: disk full" in output
    run_due_cli.backup_error = ""
    run_due_cli(DAY_7)
    assert run_due_cli.backups() == 1


def test_a_failed_run_still_makes_a_backup(run_due_cli: RunCli) -> None:
    run_due_cli.error = QuotaExceededError("used up")
    assert run_due_cli(DAY_7)[0] == EXIT_FAILED
    assert run_due_cli.backups() == 1


def test_dry_run_changes_nothing(run_due_cli: RunCli) -> None:
    for _ in range(2):
        code, output = run_due_cli(DAY_7, "--dry-run")
        assert code == EXIT_OK
        assert "day 7 of 28): collect (day 7), analyse, report (day 7)" in output
    assert run_due_cli.calls == []
    assert not run_due_cli.data.exists()


def test_run_exits_1_when_a_product_failed(run_due_cli: RunCli) -> None:
    run_due_cli.error = QuotaExceededError("used up")
    code, output = run_due_cli(DAY_7)
    assert code == EXIT_FAILED
    assert "to be tried again: Phone X" in output
    assert run_due_cli.calls == ["collect"]


def test_run_stops_when_another_one_is_busy(run_due_cli: RunCli) -> None:
    with run_due_cli.store.run_lock():
        code, output = run_due_cli(DAY_7)
    assert code == EXIT_OK
    assert "Another run is still busy" in output
    assert run_due_cli.calls == []


@pytest.mark.parametrize("missing", ["youtube_api_key", "gemini_api_key"])
def test_run_without_a_key_still_cleans_up(run_due_cli: RunCli, missing: str) -> None:
    run_due_cli.settings = replace(run_due_cli.settings, **{missing: ""})
    code, output = run_due_cli(DAY_7)
    assert code == EXIT_USAGE
    assert "Clean-up" in output
    assert "Error:" in output
    assert run_due_cli.calls == []


def test_ctrl_c_ends_the_run_and_not_just_the_step(
    run_due_cli: RunCli, monkeypatch: pytest.MonkeyPatch
) -> None:
    def press(self: FakeCollector, *args: Any) -> RunResult:
        signal.raise_signal(signal.SIGINT)
        return run_result()

    before = signal.getsignal(signal.SIGINT)
    run_due_cli.store.watch_product("Car Y", Window.from_launch(date(2027, 1, 15)))
    monkeypatch.setattr(SavingCollector, "collect", press)
    code, output = run_due_cli(DAY_7)
    assert code == EXIT_FAILED
    assert "The next run goes on from here" in output
    assert run_due_cli.calls == ["collect"]
    assert run_due_cli.backups() == 0
    assert signal.getsignal(signal.SIGINT) is before


def test_run_works_without_a_terminal_and_on_an_old_one() -> None:
    log = io.StringIO()
    Tee(log, None).write("हिन्दी")
    old = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    Tee(log, old).write("हिन्दी ok")
    Tee(log, old).flush()
    assert log.getvalue() == "हिन्दीहिन्दी ok"


def test_run_needs_a_database(tmp_path: Path) -> None:
    out = io.StringIO()
    code = main(["run"], load_settings=lambda: Settings(), out=out, err=out,
                data_dir=tmp_path, today=lambda: DAY_7)
    assert code == EXIT_USAGE
    assert "DATABASE_URL is not set" in out.getvalue()


# --- schedule ------------------------------------------------------------------------


class FakeTask(WindowsTask):
    """Never reaches Windows: every method that would is replaced."""

    def __init__(self, status: TaskStatus | None = None, error: str = "") -> None:
        self.saved = status
        self.error = error
        self.calls: list[Any] = []

    def _note(self, *call: Any) -> None:
        self.calls.append(call)
        if self.error:
            raise ScheduleError(self.error)

    def turn_on(self, folder: Path, first: time, now: datetime, **options: Any) -> None:
        self._note("on", folder, first)
        self.saved = TaskStatus(
            True, folder, (first,), datetime(2027, 1, 16, 19), None, NEVER_RUN)

    def turn_off(self) -> bool:
        self._note("off")
        return self.saved is not None

    def status(self) -> TaskStatus | None:
        self._note("status")
        return self.saved


def run_schedule_cli(argv: list[str], task: FakeTask, data: Path) -> tuple[int, str]:
    out = io.StringIO()
    code = main(["schedule", *argv], load_settings=lambda: Settings(), out=out, err=out,
                task=task, data_dir=data)
    return code, out.getvalue()


def test_schedule_on_uses_this_folder_and_19_00(tmp_path: Path) -> None:
    task = FakeTask()
    code, output = run_schedule_cli(["on"], task, tmp_path)
    assert code == EXIT_OK
    assert task.calls[0] == ("on", Path.cwd(), time(19, 0))
    assert "Schedule    : on, every day at 19:00" in output
    assert "Next start  : 2027-01-16 19:00" in output
    assert "Last start  : not started yet" in output
    run_schedule_cli(["on", "--at", "20:30"], task, tmp_path)
    assert task.calls[2][2] == time(20, 30)


def test_schedule_status_shows_the_last_result_and_log(tmp_path: Path) -> None:
    (tmp_path / "logs").mkdir()
    for name in ("2027-01-14T19-00-01.log", "2027-01-15T19-00-01.log"):
        (tmp_path / "logs" / name).write_text("")
    last = datetime(2027, 1, 15, 19, 0, 1)
    status = TaskStatus(True, Path("elsewhere"), (time(19),), None, last, 1)
    code, output = run_schedule_cli(["status"], FakeTask(status), tmp_path)
    assert code == EXIT_OK
    assert "Last start  : 2027-01-15 19:00, failed, tried again" in output
    assert "2027-01-15T19-00-01.log" in output
    assert "another folder: elsewhere" in output


def test_schedule_status_when_off_or_disabled(tmp_path: Path) -> None:
    assert "Schedule    : off" in run_schedule_cli(["status"], FakeTask(), tmp_path)[1]
    status = TaskStatus(False, Path.cwd(), (time(19),), None, None, NEVER_RUN)
    assert "disabled in Windows" in run_schedule_cli(["status"], FakeTask(status), tmp_path)[1]


def test_schedule_off_twice_is_fine(tmp_path: Path) -> None:
    status = TaskStatus(True, Path.cwd(), (time(19),), None, None, 0)
    assert run_schedule_cli(["off"], FakeTask(status), tmp_path) == (
        EXIT_OK, "Schedule    : off\n")
    assert run_schedule_cli(["off"], FakeTask(), tmp_path) == (
        EXIT_OK, "Schedule    : was already off\n")


def test_schedule_problems_exit_1(tmp_path: Path) -> None:
    for action in ("on", "off", "status"):
        code, output = run_schedule_cli([action], FakeTask(error="Windows refused: x"), tmp_path)
        assert (code, output) == (EXIT_FAILED, "Error: Windows refused: x\n")


@pytest.mark.parametrize("argv", [["on", "--at", "7pm"], ["on", "--at", "25:00"],
                                  ["off", "--at", "19:00"], []])
def test_schedule_usage_errors(argv: list[str], tmp_path: Path) -> None:
    task = FakeTask()
    try:
        code, _ = run_schedule_cli(argv, task, tmp_path)
    except SystemExit as stop:
        code = int(str(stop.code))
    assert code == EXIT_USAGE
    assert task.calls == []
