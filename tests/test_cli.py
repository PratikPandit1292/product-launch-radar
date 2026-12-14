import io
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from launch_radar.cli import EXIT_FAILED, EXIT_OK, EXIT_USAGE, build_parser, main
from launch_radar.collector import RunResult, RunSummary
from launch_radar.config import Settings
from launch_radar.quota import QuotaExceededError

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

    def collect(self, product_name: str, keywords: Sequence[str] = ()) -> RunResult:
        self.calls.append((product_name, list(keywords)))
        if self.error is not None:
            raise self.error
        return run_result()


def run_cli(
    argv: list[str], collector: FakeCollector, key: str = SECRET
) -> tuple[int, str, str, list[Settings]]:
    """Runs main() with fakes; returns exit code, stdout, stderr and settings passed on."""
    out, err = io.StringIO(), io.StringIO()
    made: list[Settings] = []

    def make(settings: Settings) -> FakeCollector:
        made.append(settings)
        return collector

    code = main(
        argv,
        load_settings=lambda: Settings(youtube_api_key=key),
        make_collector=make,
        out=out,
        err=err,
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
