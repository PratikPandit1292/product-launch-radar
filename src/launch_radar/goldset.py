"""M3 step 2: the answer key (D2, test plan 7.4).

    python -m launch_radar.goldset make     # write the labelling sheets (Excel-friendly CSV)
    python -m launch_radar.goldset save     # check your labels and store them in eval/labels/

`make` picks 100 comments (60 English, 35 Hinglish, 5 Devanagari Hindi, the products taking
turns, random but always the same for the same run files) and the 10 videos of the LLM
comparison, and writes them to `data/eval/labelling/`. Those sheets contain YouTube text, so
they stay in `data/` and are deleted 30 days after they were made (NFR-07).

`save` reads the sheets you filled in and writes `eval/labels/comments.csv` and
`eval/labels/videos.csv`, which are committed: IDs, product, language and your labels only,
never any comment text or title. Label before step 3 runs the LLM on these comments, so the
key is not influenced by the AI's answers.

Exit codes: 0 done; 1 some labels are not valid (nothing is saved); 2 used wrongly (no run
files, no sheet yet, or `make` would overwrite labelled work).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TextIO

from launch_radar.cache import RETENTION_DAYS
from launch_radar.collector import DEFAULT_RUNS_DIR
from launch_radar.preprocess import Language, PreparedComment, prepare_run

DEFAULT_SHEETS_DIR = Path("data/eval/labelling")
DEFAULT_LABELS_DIR = Path("eval/labels")
GUIDE = "docs/04-testing/labelling-guide.md"
SEED = 20261226  # fixed, so the same run files always give the same sample

COMMENT_TARGETS: dict[Language, int] = {"en": 60, "hinglish": 35, "hi": 5}
# The 10 videos of the LLM comparison (docs/04-testing/llm-comparison.md): 5 en, 5 hi.
COMPARISON_VIDEOS = (
    "4zb-7qJu9Pk",
    "rng_yUSwrgU",
    "ubLVIn2Q4pQ",
    "hc8pWLBgt5Y",
    "SnrcDjItS8s",
    "sOK5gF3xrgI",
    "CQRH7UdArkc",
    "B0t8euFW1f8",
    "VA0ReGkygFk",
    "YfetmXbyZzM",
)

COMMENT_SHEET_COLUMNS = ("n", "product", "language", "comment", "label", "comment_id", "video_id")
VIDEO_SHEET_COLUMNS = (
    "n", "product", "language", "title", "link",
    "overall", "topic_1", "topic_2", "topic_3", "video_id",
)
# What is committed: never a text column (a test checks this).
COMMENT_LABEL_COLUMNS = ("comment_id", "video_id", "product", "language", "label")
VIDEO_LABEL_COLUMNS = (
    "video_id", "product", "language", "overall", "topic_1", "topic_2", "topic_3"
)

LABELS = {
    "positive": "positive", "pos": "positive", "p": "positive", "+": "positive",
    "neutral": "neutral", "neu": "neutral", "n": "neutral", "0": "neutral",
    "negative": "negative", "neg": "negative", "x": "negative", "-": "negative",
    "skip": "skip", "s": "skip",
}
MADE_FILE = "made.json"  # when the sheets were made, for the 30-day purge


class UsageError(Exception):
    """The command cannot run as asked (exit 2)."""


# --- picking -----------------------------------------------------------------------


@dataclass(frozen=True)
class PickedComment:
    product: str
    comment: PreparedComment


@dataclass(frozen=True)
class PickedVideo:
    video_id: str
    product: str
    language: str
    title: str


def newest_runs(runs_dir: Path) -> list[Path]:
    """The newest run file of every product, products in name order."""
    if not runs_dir.is_dir():
        return []
    newest = (sorted(folder.glob("*.json")) for folder in sorted(runs_dir.iterdir()))
    return [files[-1] for files in newest if files]


def pick_comments(
    by_product: dict[str, list[PreparedComment]],
    targets: dict[Language, int] = COMMENT_TARGETS,
    seed: int = SEED,
) -> list[PickedComment]:
    """For each language, products take turns giving a random comment until the target is
    reached; a product with too few gives what it has and the others fill in."""
    rng = random.Random(seed)
    picked: list[PickedComment] = []
    for language, target in targets.items():
        queues: list[list[PickedComment]] = []
        for product in sorted(by_product):
            pool = sorted(
                (c for c in by_product[product] if c.language == language),
                key=lambda c: c.comment_id,
            )
            rng.shuffle(pool)
            queues.append([PickedComment(product, c) for c in pool])
        chosen: list[PickedComment] = []
        while len(chosen) < target and any(queues):
            for queue in queues:
                if queue and len(chosen) < target:
                    chosen.append(queue.pop(0))
        picked.extend(chosen)
    return picked


def pick_videos(runs: Sequence[dict[str, Any]]) -> list[PickedVideo]:
    """The comparison videos, with product, language and title from the run files."""
    found: dict[str, PickedVideo] = {}
    for run in runs:
        product = str(run.get("summary", {}).get("product") or "")
        for record in run.get("videos", []):
            details = record.get("details") or {}
            transcript = (record.get("transcript") or {}).get("transcript") or {}
            video_id = str(details.get("video_id") or "")
            if video_id in COMPARISON_VIDEOS:
                found[video_id] = PickedVideo(
                    video_id, product, str(transcript.get("language") or ""),
                    str(details.get("title") or ""),
                )
    return [found.get(v, PickedVideo(v, "", "", "")) for v in COMPARISON_VIDEOS]


# --- the sheets --------------------------------------------------------------------


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[Sequence[Any]], *,
              excel: bool) -> None:
    """Write the whole file or nothing. `excel`: add the UTF-8 marker Excel needs to show
    Hindi correctly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig" if excel else "utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\r\n" if excel else "\n")
        writer.writerow(columns)
        writer.writerows(rows)
    os.replace(tmp, path)


def read_sheet(path: Path) -> list[dict[str, str]]:
    """Rows of a sheet saved by Excel or a text editor: `,` or `;`, with or without the
    UTF-8 marker. Raises `UsageError` if it is not UTF-8 (Excel's plain "CSV" format)."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise UsageError(
            f"{path} is not saved as UTF-8, so Hindi text was lost. In Excel use "
            "File > Save As > 'CSV UTF-8 (Comma delimited)'"
        ) from None
    first = text.split("\n", 1)[0]
    delimiter = ";" if first.count(";") > first.count(",") else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    return [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in reader]


def sheet_has_labels(path: Path) -> bool:
    if not path.is_file():
        return False
    rows = read_sheet(path)
    return any(row.get("label") or row.get("overall") for row in rows)


def sheets_expired(sheets_dir: Path, now: datetime, days: int = RETENTION_DAYS) -> bool:
    """Whether the folder exists and its sheets were made more than `days` ago."""
    made = sheets_dir / MADE_FILE
    if not sheets_dir.is_dir():
        return False
    try:
        made_at = datetime.fromisoformat(json.loads(made.read_text(encoding="utf-8"))["made_at"])
        return made_at < now - timedelta(days=days)
    except (OSError, ValueError, KeyError, TypeError):
        return True  # unknown age: treat as old


def purge_old_sheets(sheets_dir: Path, now: datetime, days: int = RETENTION_DAYS) -> bool:
    """Delete the sheets (they hold YouTube text) 30 days after they were made (NFR-07)."""
    expired = sheets_expired(sheets_dir, now, days)
    if expired:
        shutil.rmtree(sheets_dir)
    return expired


# --- make --------------------------------------------------------------------------


def make(
    runs_dir: Path, sheets_dir: Path, now: datetime, *, force: bool = False
) -> tuple[list[PickedComment], list[PickedVideo]]:
    comments_path, videos_path = sheets_dir / "comments.csv", sheets_dir / "videos.csv"
    purge_old_sheets(sheets_dir, now)
    if not force and (sheet_has_labels(comments_path) or sheet_has_labels(videos_path)):
        raise UsageError(
            f"{sheets_dir} already has labels in it. Run 'save' first, or add --force to "
            "start again (your labels in the sheet are lost)"
        )
    paths = newest_runs(runs_dir)
    if not paths:
        raise UsageError(f"no run files in {runs_dir}. Run: launch-radar collect \"<product>\"")
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    by_product = {
        str(run["summary"]["product"]): prepare_run(run).comments for run in runs
    }
    comments = pick_comments(by_product)
    videos = pick_videos(runs)
    write_csv(
        comments_path,
        COMMENT_SHEET_COLUMNS,
        [
            (n, p.product, p.comment.language, p.comment.text, "", p.comment.comment_id,
             p.comment.video_id)
            for n, p in enumerate(comments, start=1)
        ],
        excel=True,
    )
    write_csv(
        videos_path,
        VIDEO_SHEET_COLUMNS,
        [
            (n, v.product, v.language, v.title, f"https://www.youtube.com/watch?v={v.video_id}",
             "", "", "", "", v.video_id)
            for n, v in enumerate(videos, start=1)
        ],
        excel=True,
    )
    (sheets_dir / MADE_FILE).write_text(
        json.dumps({"made_at": now.isoformat()}), encoding="utf-8"
    )
    return comments, videos


# --- save --------------------------------------------------------------------------


@dataclass(frozen=True)
class SaveResult:
    comments_labelled: int
    comments_total: int
    videos_labelled: int
    videos_total: int
    problems: list[str]


def _label(value: str) -> str | None:
    return LABELS.get(value.strip().lower())


def _require(rows: list[dict[str, str]], columns: Sequence[str], name: str) -> None:
    missing = [c for c in columns if rows and c not in rows[0]]
    if missing:
        raise UsageError(f"{name} is missing column(s): {', '.join(missing)}. Run 'make' again")


def save(sheets_dir: Path, labels_dir: Path) -> SaveResult:
    """Check both sheets; if every filled-in label is valid, store the labelled rows."""
    comments_path, videos_path = sheets_dir / "comments.csv", sheets_dir / "videos.csv"
    if not comments_path.is_file() or not videos_path.is_file():
        raise UsageError(f"no sheets in {sheets_dir}. Run: python -m launch_radar.goldset make")
    comment_rows, video_rows = read_sheet(comments_path), read_sheet(videos_path)
    _require(comment_rows, ("label", "comment_id", "video_id", "product", "language"),
             "comments.csv")
    _require(video_rows, ("overall", "topic_1", "topic_2", "topic_3", "video_id", "product",
                          "language"), "videos.csv")

    problems: list[str] = []
    comment_labels: list[tuple[str, ...]] = []
    for row_number, row in enumerate(comment_rows, start=2):  # row 1 is the header
        if not row["label"]:
            continue
        label = _label(row["label"])
        if label is None:
            problems.append(f"comments.csv row {row_number}: '{row['label']}' is not a label")
            continue
        comment_labels.append(
            (row["comment_id"], row["video_id"], row["product"], row["language"], label)
        )
    video_labels: list[tuple[str, ...]] = []
    for row_number, row in enumerate(video_rows, start=2):
        if not row["overall"]:
            continue
        label = _label(row["overall"])
        if label is None:
            problems.append(f"videos.csv row {row_number}: '{row['overall']}' is not a label")
            continue
        topics = [" ".join(row[f"topic_{i}"].lower().split()) for i in (1, 2, 3)]
        video_labels.append((row["video_id"], row["product"], row["language"], label, *topics))

    if not problems:
        write_csv(labels_dir / "comments.csv", COMMENT_LABEL_COLUMNS, comment_labels,
                  excel=False)
        write_csv(labels_dir / "videos.csv", VIDEO_LABEL_COLUMNS, video_labels, excel=False)
    return SaveResult(
        len(comment_labels), len(comment_rows), len(video_labels), len(video_rows), problems
    )


# --- command line ------------------------------------------------------------------


def main(
    argv: Sequence[str] | None = None,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    sheets_dir: Path = DEFAULT_SHEETS_DIR,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    parser = argparse.ArgumentParser(
        prog="python -m launch_radar.goldset", description="The hand-labelled answer key (D2)."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make_cmd = commands.add_parser("make", help="write the labelling sheets")
    make_cmd.add_argument("--force", action="store_true", help="overwrite labelled sheets")
    commands.add_parser("save", help="check the labels and store them in eval/labels/")
    args = parser.parse_args(argv)

    try:
        if args.command == "make":
            comments, videos = make(runs_dir, sheets_dir, clock(), force=args.force)
            by_language: dict[str, int] = {}
            for picked in comments:
                lang = picked.comment.language
                by_language[lang] = by_language.get(lang, 0) + 1
            counts = ", ".join(f"{lang} {n}" for lang, n in by_language.items())
            print(f"Comments : {len(comments)} ({counts})", file=out)
            print(f"Videos   : {len(videos)}", file=out)
            print(f"Sheets   : {sheets_dir / 'comments.csv'} and videos.csv", file=out)
            print(f"Guide    : {GUIDE}", file=out)
            short = [t for t, target in COMMENT_TARGETS.items()
                     if by_language.get(t, 0) < target]
            if short:
                print(f"Note     : not enough comments in: {', '.join(short)}", file=out)
            return 0
        result = save(sheets_dir, labels_dir)
    except UsageError as exc:
        print(f"Error: {exc}", file=err)
        return 2

    for problem in result.problems:
        print(problem, file=err)
    if result.problems:
        print(f"Nothing saved: fix the {len(result.problems)} row(s) above and run save again",
              file=err)
        return 1
    print(f"Comments : {result.comments_labelled} of {result.comments_total} labelled", file=out)
    print(f"Videos   : {result.videos_labelled} of {result.videos_total} labelled", file=out)
    print(f"Saved in : {labels_dir} (IDs and labels only, no YouTube text)", file=out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
