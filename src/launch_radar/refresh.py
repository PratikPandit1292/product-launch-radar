"""Fetch the answer keys' YouTube texts again by ID, so accuracy can still be measured
after the 30-day deletion (M4, NFR-07, D2).

    python -m launch_radar.refresh

Why: `eval/labels/` keeps IDs and labels only, and the run files that held the texts are
deleted 30 days after fetching. This asks YouTube for exactly those comments (`comments.list`)
and for the details and transcripts of the answer-key videos.

One file per product, `data/eval/refresh/<product>/<time>.json`, in the run file's shape:
- `evaluate` and `recheck` look there as well as in `data/runs`.
- `launch-radar extract "<product>" --run <file> --redo` analyses its videos again.
It is not in `data/runs`, because it is a hand-picked sample and not a real run. Like all
YouTube data it is deleted after 30 days: refresh again when it is needed again.

A comment that was edited after it was labelled has a doubtful label, and one that was
deleted cannot be scored. Both are counted here (numbers only); their IDs are in the file
under `refresh`. No commenter names or IDs are requested or stored (D5).

Cost: 1 unit per 50 comments and 1 per 50 videos of each product (6 units for the 160
comments of M3), a few more if YouTube rejects a batch because of a deleted comment.
Transcripts use no quota.

Exit codes: 0 files written; 1 YouTube refused, the quota ran out or nothing could be
fetched; 2 used wrongly (no YouTube key, no answer key).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx

from launch_radar.collector import (
    DEFAULT_RUNS_DIR,
    MAX_CONSECUTIVE_BLOCKS,
    RUN_SCHEMA_VERSION,
    TRANSCRIPT_PAUSE_S,
    grade,
    slugify,
)
from launch_radar.compare import DEFAULT_EVAL_DIR
from launch_radar.config import Settings
from launch_radar.evaluate import (
    REFRESH_FOLDER,
    GoldComment,
    UsageError,
    all_texts,
    load_gold,
    purge_old_refreshes,
)
from launch_radar.goldset import DEFAULT_LABELS_DIR
from launch_radar.quota import QuotaExceededError, QuotaTracker
from launch_radar.transcripts import (
    TranscriptProvider,
    TranscriptResult,
    YouTubeTranscriptProvider,
)
from launch_radar.youtube import (
    MAX_RESULTS_PER_PAGE,
    CommentLookup,
    CommentsResult,
    VideoDetails,
    YouTubeClient,
    error_reason,
)

COMMENT_KEYS = ("comments.csv", "fresh_comments.csv")
VIDEO_KEY = "videos.csv"
NOT_REQUESTED = "not_requested"  # transcript status of a video that only has comments here
# When the texts behind the answer keys were fetched and labelled. A run file up to
# LABELLED_BY has the text as it was labelled; once those are gone, an edit on or after
# FETCHED_FROM may have changed it. Update both when an answer key is made or re-checked.
FETCHED_FROM = date(2026, 12, 13)
LABELLED_BY = date(2026, 12, 29)


@dataclass(frozen=True)
class Target:
    """What the answer keys need for one product."""

    product: str
    comments: list[GoldComment]
    videos: list[str]  # answer-key videos: details and transcript

    @property
    def video_ids(self) -> list[str]:
        """The answer-key videos, then the videos of the comments."""
        return list(dict.fromkeys([*self.videos, *(c.video_id for c in self.comments)]))

    @property
    def units(self) -> int:
        """The expected quota cost."""
        return sum(
            -(-count // MAX_RESULTS_PER_PAGE)
            for count in (len(self.comments), len(self.video_ids))
        )


@dataclass(frozen=True)
class ProductResult:
    """One product's refreshed file, and what to tell the user about it."""

    product: str
    path: Path | None  # None when nothing could be fetched
    asked: int
    found: int
    gone: list[str]  # comment IDs YouTube no longer has
    failed: list[str]  # comment IDs whose request failed: try again later
    compared: int  # comments whose labelled text is still in a run file
    changed: list[str]  # of those, the ones with another text now
    maybe_edited: list[str]  # not comparable, but edited since FETCHED_FROM
    transcripts: dict[str, int]  # status -> videos
    no_details: int  # answer-key videos without a title and description


# --- what to fetch -----------------------------------------------------------------


def load_targets(labels_dir: Path) -> list[Target]:
    """The IDs in the answer keys, per product in name order. Comments labelled "skip" are
    included, because the blind re-check needs them. Raises `UsageError` if a file is
    missing or not valid."""
    comments: dict[str, GoldComment] = {}
    for name in COMMENT_KEYS:
        for gold in load_gold(labels_dir / name):
            comments.setdefault(gold.comment_id, gold)
    path = labels_dir / VIDEO_KEY
    if not path.is_file():
        raise UsageError(f"no answer key at {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if any(not row.get("video_id") or not row.get("product") for row in rows):
        raise UsageError(f"{path} has a row without video_id or product")
    products = {c.product for c in comments.values()} | {row["product"] for row in rows}
    return [
        Target(
            product,
            [c for c in comments.values() if c.product == product],
            list(dict.fromkeys(r["video_id"] for r in rows if r["product"] == product)),
        )
        for product in sorted(products)
    ]


# --- fetching ----------------------------------------------------------------------


def fetch_details(client: YouTubeClient, video_ids: list[str]) -> dict[str, VideoDetails]:
    """Details by video ID. A server error or timeout gives none (NFR-04): the texts are
    what matters here. An error that affects every request, such as a bad key, raises."""
    try:
        return {d.video_id: d for d in client.get_video_details(video_ids)}
    except httpx.TransportError:
        return {}
    except httpx.HTTPStatusError as exc:
        if not exc.response.is_server_error:
            raise
        return {}


def fetch_transcripts(
    provider: TranscriptProvider, video_ids: Sequence[str], sleep: Callable[[float], None]
) -> dict[str, TranscriptResult]:
    """Transcripts one by one, with the collector's pause, and none after
    MAX_CONSECUTIVE_BLOCKS blocks in a row (R1)."""
    results: dict[str, TranscriptResult] = {}
    blocks_in_a_row = 0
    for video_id in video_ids:
        if blocks_in_a_row >= MAX_CONSECUTIVE_BLOCKS:
            results[video_id] = TranscriptResult(video_id, "blocked")
            continue
        if results:
            sleep(TRANSCRIPT_PAUSE_S)
        results[video_id] = provider.fetch(video_id)
        blocked = results[video_id].status == "blocked"
        blocks_in_a_row = blocks_in_a_row + 1 if blocked else 0
    return results


# --- did a text change since it was labelled? ---------------------------------------


def labelled_texts(product: str, runs_dir: Path) -> dict[str, str]:
    """Comment ID -> text as it was when labelled, from the run files that are left (up to
    LABELLED_BY, newest first)."""
    texts: dict[str, str] = {}
    for path in sorted((runs_dir / slugify(product)).glob("*.json"), reverse=True):
        if path.name[:10] > LABELLED_BY.isoformat():  # named after the start time
            continue
        try:
            found = all_texts(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):
            continue  # not a readable run file: try the next one
        for comment_id, text in found.items():
            texts.setdefault(comment_id, text)
    return texts


# --- writing -----------------------------------------------------------------------


def _video_record(
    video_id: str,
    details: VideoDetails | None,
    comments: CommentsResult,
    transcript: TranscriptResult | None,
) -> dict[str, Any]:
    """One video in the run file's shape. `transcript` None means it was not asked for."""
    known = details or VideoDetails(video_id, "", "", "", "", 0, 0, None, None)
    return {
        "details": asdict(known),
        "comments": asdict(comments),
        "transcript": asdict(transcript) if transcript else {
            "video_id": video_id, "status": NOT_REQUESTED, "transcript": None
        },
        "data_quality": grade(comments, transcript or TranscriptResult(video_id, "error")),
    }


def write_product(
    target: Target,
    lookup: CommentLookup,
    details: dict[str, VideoDetails],
    transcripts: dict[str, TranscriptResult],
    *,
    runs_dir: Path,
    refresh_dir: Path,
    started_at: datetime,
    finished_at: datetime,
    units_used: int,
) -> ProductResult:
    """Write one product's file (unless there is nothing to keep) and sum it up."""
    new = all_texts({"videos": [{"comments": asdict(CommentsResult("", "ok", lookup.comments))}]})
    asked = [c.comment_id for c in target.comments]
    gone = [cid for cid in asked if cid not in new and cid not in lookup.failed]
    old = labelled_texts(target.product, runs_dir)
    comparable = [cid for cid in asked if cid in new and cid in old]
    changed = [cid for cid in comparable if new[cid] != old[cid]]
    maybe_edited = [
        cid for cid in asked
        if cid in new and cid not in old
        and lookup.updated_at.get(cid, "")[:10] >= FETCHED_FROM.isoformat()
    ]
    statuses: Counter[str] = Counter(transcripts[v].status for v in target.videos)
    path: Path | None = None
    if new or statuses["ok"]:
        videos = [
            _video_record(
                video_id,
                details.get(video_id),
                CommentsResult(
                    video_id, "ok", [c for c in lookup.comments if c.video_id == video_id]
                ),
                transcripts[video_id] if video_id in target.videos else None,
            )
            for video_id in target.video_ids
        ]
        record = {
            "schema": RUN_SCHEMA_VERSION,
            "summary": {
                "product": target.product,
                "keywords": [],
                "started_at": started_at.isoformat(),
                "finished_at": finished_at.isoformat(),
                "stage_seconds": {},
                "counts": {
                    "videos": len(videos),
                    "comments": len(lookup.comments),
                    **{f"transcripts_{status}": n for status, n in sorted(statuses.items())},
                },
                "quota": {"search_calls_used": 0, "units_used": units_used},
            },
            "fetched_at": {"comments": {}, "transcript": {}},  # all fetched by this run
            "refresh": {
                "comments_gone": gone,
                "comments_failed": lookup.failed,
                "text_changed": changed,
                "maybe_edited": maybe_edited,
            },
            "videos": videos,
        }
        folder = refresh_dir / slugify(target.product)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{started_at.astimezone(UTC):%Y-%m-%dT%H-%M-%SZ}.json"
        tmp = path.with_suffix(".json.tmp")  # a crash never leaves half a file
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    return ProductResult(
        target.product, path, len(asked), len(new), gone, lookup.failed,
        len(comparable), changed, maybe_edited, dict(statuses),
        sum(v not in details for v in target.videos),
    )


def refresh(
    targets: Sequence[Target],
    client: YouTubeClient,
    provider: TranscriptProvider,
    *,
    runs_dir: Path,
    refresh_dir: Path,
    sleep: Callable[[float], None],
    clock: Callable[[], datetime],
) -> list[ProductResult]:
    """Fetch everything the answer keys need and write one file per product."""
    started_at = clock()
    client.quota.ensure_can_afford(units=sum(t.units for t in targets))
    lookups = [
        client.get_comments_by_id({c.comment_id: c.video_id for c in t.comments})
        for t in targets
    ]
    details = [fetch_details(client, t.video_ids) for t in targets]
    transcripts = fetch_transcripts(provider, [v for t in targets for v in t.videos], sleep)
    finished_at = clock()
    return [
        write_product(
            target, lookup, known, transcripts, runs_dir=runs_dir, refresh_dir=refresh_dir,
            started_at=started_at, finished_at=finished_at, units_used=client.quota.units_used,
        )
        for target, lookup, known in zip(targets, lookups, details, strict=True)
    ]


# --- command line ------------------------------------------------------------------


def print_result(r: ProductResult, out: Callable[[str], None]) -> None:
    out(f"--- {r.product} ---")
    out(f"Comments    : {r.found} of {r.asked} found, {len(r.gone)} no longer on YouTube, "
        f"{len(r.failed)} failed")
    out(f"Changed text: {len(r.changed)} of the {r.compared} whose labelled text is still in "
        "a run file")
    if r.maybe_edited:
        out(f"Maybe edited: {len(r.maybe_edited)} more were edited since {FETCHED_FROM} (no "
            "old text to compare)")
    listed = ", ".join(f"{status} {n}" for status, n in sorted(r.transcripts.items()))
    out(f"Transcripts : {listed or 'none asked for'}")
    if r.no_details:
        out(f"Note        : no title or description for {r.no_details} answer-key video(s)")
    if r.path is None:
        out("Nothing was fetched, so no file was written")
        return
    out(f"Saved in    : {r.path}")
    if r.transcripts.get("ok"):
        out(f'Extract with: launch-radar extract "{r.product}" --run "{r.path}" --redo')


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    http: httpx.Client | None = None,
    provider: TranscriptProvider | None = None,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    eval_dir: Path = DEFAULT_EVAL_DIR,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    out: Callable[[str], None] = print,
) -> int:
    argparse.ArgumentParser(
        prog="python -m launch_radar.refresh",
        description="Fetch the answer keys' comments and transcripts again by ID "
                    "(a few YouTube quota units, no LLM call).",
    ).parse_args(argv)
    refresh_dir = eval_dir / REFRESH_FOLDER
    deleted = purge_old_refreshes(refresh_dir, clock())
    if deleted:
        out(f"Deleted {deleted} refreshed file(s) older than 30 days")
    try:
        targets = load_targets(labels_dir)
    except UsageError as exc:
        out(f"Error: {exc}")
        return 2
    settings = settings or Settings.from_env()
    if not settings.youtube_api_key:
        out("Missing in .env: YOUTUBE_API_KEY")
        return 2

    client = YouTubeClient(settings.youtube_api_key, QuotaTracker(), http)
    try:
        results = refresh(
            targets, client, provider or YouTubeTranscriptProvider(), runs_dir=runs_dir,
            refresh_dir=refresh_dir, sleep=sleep, clock=clock,
        )
    except QuotaExceededError as exc:
        out(f"Error: not enough quota: {exc}")
        return 1
    except httpx.HTTPStatusError as exc:
        reason = error_reason(exc.response) or exc.response.reason_phrase
        out(f"Error: YouTube refused the request (HTTP {exc.response.status_code}: {reason})")
        return 1
    for result in results:
        print_result(result, out)
    out(f"Quota used  : {client.quota.units_used} units")
    if any(r.failed or r.transcripts.get("blocked") or r.transcripts.get("error")
           for r in results):
        out("Some parts failed: run this again later to get them")
    return 0 if any(r.path for r in results) else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
