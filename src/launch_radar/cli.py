"""Command line: `launch-radar collect "iPhone 17" -k camera -k battery`.

Exit codes (the scheduler at M4 relies on them):
    0  the run finished and the run file was written
    1  the run failed: not enough quota, YouTube refused the request, or no connection
    2  the command was used wrongly: no API key, or an empty product name
Error messages are one line and never contain the API key.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import Protocol, TextIO

import httpx

from launch_radar.cache import JsonCache
from launch_radar.collector import Collector, RunResult
from launch_radar.config import Settings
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
    return parser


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


def main(
    argv: Sequence[str] | None = None,
    load_settings: Callable[[], Settings] = Settings.from_env,
    make_collector: Callable[[Settings], RunsCollection] = default_collector,
    out: TextIO | None = None,
    err: TextIO | None = None,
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
