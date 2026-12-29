"""M3 step 4: a fresh set of hand-labelled comments for the final, fair check (D2, NFR-10).

    python -m launch_radar.freshset make     # 60 new comments, none from the answer key
    python -m launch_radar.freshset save     # check the labels, store IDs and labels only

Why: comment prompt c2 was written while looking at the answer key's 100 comments, so
scores on those are a little flattering. These 60 comments were never used for tuning:
they decide the default comment prompt and ADR-0004 (`docs/04-testing/evaluation.md`).

`make` picks 30 English, 27 Hinglish and 3 Devanagari comments from the newest run file of
each product (products taking turns, fixed seed), leaving out every comment already in the
answer key. The sheet in `data/eval/fresh/` holds YouTube text, so it is deleted 30 days
after `make` (NFR-07). `save` needs every row labelled and writes
`eval/labels/fresh_comments.csv` in the answer key's format, so the accuracy tool reads it
with `--labels`.

Exit codes: 0 done; 1 some labels are missing or not valid (nothing is saved); 2 used wrongly.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from launch_radar.collector import DEFAULT_RUNS_DIR
from launch_radar.goldset import (
    COMMENT_LABEL_COLUMNS,
    COMMENT_SHEET_COLUMNS,
    LABELS,
    MADE_FILE,
    PickedComment,
    UsageError,
    newest_runs,
    pick_comments,
    purge_old_sheets,
    read_sheet,
    sheet_has_labels,
    write_csv,
)
from launch_radar.preprocess import Language, prepare_run

DEFAULT_SHEET_DIR = Path("data/eval/fresh")
DEFAULT_ANSWER_KEY = Path("eval/labels/comments.csv")
DEFAULT_OUT = Path("eval/labels/fresh_comments.csv")
FRESH_TARGETS: dict[Language, int] = {"en": 30, "hinglish": 27, "hi": 3}
SEED = 20261229  # not the answer key's seed
GUIDE = "docs/04-testing/labelling-guide.md"


def answer_key_ids(path: Path) -> set[str]:
    """Comment IDs already in the answer key (none if there is no answer key yet)."""
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["comment_id"].strip() for row in csv.DictReader(handle)}


def make(
    runs_dir: Path,
    answer_key: Path,
    sheet_dir: Path,
    now: datetime,
    *,
    force: bool = False,
    targets: dict[Language, int] = FRESH_TARGETS,
) -> list[PickedComment]:
    sheet = sheet_dir / "comments.csv"
    purge_old_sheets(sheet_dir, now)
    if not force and sheet_has_labels(sheet):
        raise UsageError(
            f"{sheet} already has labels in it. Run 'save' first, or add --force to start "
            "again (your labels in the sheet are lost)"
        )
    paths = newest_runs(runs_dir)
    if not paths:
        raise UsageError(f"no run files in {runs_dir}. Run: launch-radar collect \"<product>\"")
    exclude = answer_key_ids(answer_key)
    by_product = {}
    for path in paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        by_product[str(run["summary"]["product"])] = [
            c for c in prepare_run(run).comments if c.comment_id not in exclude
        ]
    picked = pick_comments(by_product, targets, SEED)
    write_csv(
        sheet,
        COMMENT_SHEET_COLUMNS,
        [
            (n, p.product, p.comment.language, p.comment.text, "", p.comment.comment_id,
             p.comment.video_id)
            for n, p in enumerate(picked, start=1)
        ],
        excel=True,
    )
    (sheet_dir / MADE_FILE).write_text(json.dumps({"made_at": now.isoformat()}),
                                       encoding="utf-8")
    return picked


@dataclass(frozen=True)
class FreshResult:
    labels: dict[str, int]  # label -> count
    languages: dict[str, int]  # language -> count
    problems: list[str]


def save(sheet_dir: Path, out_path: Path, answer_key: Path) -> FreshResult:
    """Check the sheet; if every row has a valid label, store IDs and labels only."""
    sheet = sheet_dir / "comments.csv"
    if not sheet.is_file():
        raise UsageError(f"no fresh sheet in {sheet_dir}. Run: python -m launch_radar.freshset "
                         "make")
    rows = read_sheet(sheet)
    needed = ("label", "comment_id", "video_id", "product", "language")
    missing = [c for c in needed if rows and c not in rows[0]]
    if missing:
        raise UsageError(f"comments.csv is missing column(s): {', '.join(missing)}. "
                         "Run 'make' again")
    exclude = answer_key_ids(answer_key)
    problems: list[str] = []
    saved: list[tuple[str, ...]] = []
    seen: set[str] = set()
    for row_number, row in enumerate(rows, start=2):  # row 1 is the header
        cid = row["comment_id"]
        label = LABELS.get(row["label"].strip().lower())
        if cid in seen:
            problems.append(f"comments.csv row {row_number}: comment appears twice")
        elif cid in exclude:
            problems.append(f"comments.csv row {row_number}: already in the answer key")
        elif not row["label"]:
            problems.append(f"comments.csv row {row_number}: no label yet")
        elif label is None:
            problems.append(f"comments.csv row {row_number}: '{row['label']}' is not a label")
        else:
            saved.append((cid, row["video_id"], row["product"], row["language"], label))
        seen.add(cid)
    if not rows:
        problems.append("comments.csv has no rows. Run 'make' again")
    if problems:
        return FreshResult({}, {}, problems)
    write_csv(out_path, COMMENT_LABEL_COLUMNS, saved, excel=False)
    return FreshResult(
        dict(Counter(row[4] for row in saved).most_common()),
        dict(Counter(row[3] for row in saved).most_common()),
        [],
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    answer_key: Path = DEFAULT_ANSWER_KEY,
    sheet_dir: Path = DEFAULT_SHEET_DIR,
    out_path: Path = DEFAULT_OUT,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    parser = argparse.ArgumentParser(
        prog="python -m launch_radar.freshset",
        description="Fresh hand-labelled comments for the final check (no AI calls).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make_cmd = commands.add_parser("make", help="write the fresh labelling sheet")
    make_cmd.add_argument("--force", action="store_true", help="overwrite a labelled sheet")
    commands.add_parser("save", help="store the labels in eval/labels/fresh_comments.csv")
    args = parser.parse_args(argv)

    try:
        if args.command == "make":
            picked = make(runs_dir, answer_key, sheet_dir, clock(), force=args.force)
            counts = Counter(p.comment.language for p in picked)
            listed = ", ".join(f"{lang} {counts[lang]}" for lang in FRESH_TARGETS)
            print(f"Comments : {len(picked)} ({listed}), none from the answer key", file=out)
            short = [lang for lang, n in FRESH_TARGETS.items() if counts[lang] < n]
            if short:
                print(f"Note     : not enough comments in: {', '.join(short)}", file=out)
            print(f"Sheet    : {sheet_dir / 'comments.csv'}", file=out)
            print(f"Guide    : {GUIDE}", file=out)
            return 0
        result = save(sheet_dir, out_path, answer_key)
    except UsageError as exc:
        print(f"Error: {exc}", file=err)
        return 2

    for problem in result.problems:
        print(problem, file=err)
    if result.problems:
        print(f"Nothing saved: fix the {len(result.problems)} row(s) above and run save again",
              file=err)
        return 1
    total = sum(result.labels.values())
    print(f"Saved    : {total} comments in {out_path} (IDs and labels only)", file=out)
    print("Labels   : " + ", ".join(f"{k} {v}" for k, v in result.labels.items()), file=out)
    print("Languages: " + ", ".join(f"{k} {v}" for k, v in result.languages.items()), file=out)
    print(f"Next     : python -m launch_radar.evaluate --only main --labels {out_path} "
          "--prompt c1", file=out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
