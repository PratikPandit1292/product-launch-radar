"""M3 step 2b: a blind re-check of the answer key (D2).

    python -m launch_radar.recheck make     # a fresh sheet of all answer-key comments
    python -m launch_radar.recheck save     # store the re-checked labels, keep the first ones

Why: the first accuracy run (docs/04-testing/evaluation.md) showed answer-key labels that
depart from the labelling guide. Re-labelling **all** comments, not only those the AI
disagreed with, without seeing the first label or any AI answer, fixes slips without
steering the key towards the AI.

`make` writes `data/eval/recheck/comments.csv` in the goldset sheet format, with an empty
label column, in a new random order. It holds YouTube text, so it is deleted 30 days after
`make` (NFR-07).

`save` needs every row labelled. It writes `eval/labels/comments.csv` with the re-checked
`label` and the original in `first_label` (IDs and labels only). Then it prints how often
the two passes agree, what changed, and the first accuracy run re-scored against the new
labels. The re-score reuses that run's AI answers, so only the labels differ.

Exit codes: 0 done; 1 some labels are missing or not valid (nothing is saved); 2 used wrongly.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from launch_radar.collector import DEFAULT_RUNS_DIR
from launch_radar.compare import DEFAULT_EVAL_DIR
from launch_radar.evaluate import (
    DEFAULT_LABELS,
    FOLDER_PREFIX,
    REFRESH_FOLDER,
    SKIP,
    GoldComment,
    Scores,
    UsageError,
    find_texts,
    load_gold,
    purge_old_refreshes,
    score,
)
from launch_radar.goldset import (
    COMMENT_SHEET_COLUMNS,
    LABELS,
    MADE_FILE,
    purge_old_sheets,
    read_sheet,
    sheet_has_labels,
    write_csv,
)
from launch_radar.preprocess import HINDI_LANGUAGES

DEFAULT_SHEET_DIR = Path("data/eval/recheck")
SEED = 20261228  # not the goldset seed: a new order
SAVED_COLUMNS = ("comment_id", "video_id", "product", "language", "label", "first_label")
GUIDE = "docs/04-testing/labelling-guide.md"


# --- make --------------------------------------------------------------------------


def first_labels(path: Path) -> dict[str, str]:
    """The first-pass label of every answer-key comment: `first_label` if the key was
    already re-checked, else `label`. Saving twice never loses the original."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        row["comment_id"].strip(): (row.get("first_label") or row["label"]).strip()
        for row in rows
    }


def make(
    labels_path: Path,
    runs_dir: Path,
    sheet_dir: Path,
    now: datetime,
    *,
    refresh_dir: Path,
    force: bool = False,
) -> tuple[int, list[GoldComment]]:
    """Write the re-check sheet. Returns how many rows it has and the comments whose text
    was not found (they keep their label)."""
    sheet = sheet_dir / "comments.csv"
    purge_old_sheets(sheet_dir, now)
    purge_old_refreshes(refresh_dir, now)
    if not force and sheet_has_labels(sheet):
        raise UsageError(
            f"{sheet} already has labels in it. Run 'save' first, or add --force to start "
            "again (your labels in the sheet are lost)"
        )
    gold = load_gold(labels_path)
    items, missing = find_texts(gold, runs_dir, refresh_dir)
    if not items:
        raise UsageError(
            f"none of the answer key's comments are in the run files in {runs_dir}. Fetch "
            "them again with: python -m launch_radar.refresh"
        )
    order = sorted(items, key=lambda i: i.gold.comment_id)
    random.Random(SEED).shuffle(order)
    write_csv(
        sheet,
        COMMENT_SHEET_COLUMNS,
        [
            (n, i.gold.product, i.gold.language, i.text, "", i.gold.comment_id,
             i.gold.video_id)
            for n, i in enumerate(order, start=1)
        ],
        excel=True,
    )
    (sheet_dir / MADE_FILE).write_text(json.dumps({"made_at": now.isoformat()}),
                                       encoding="utf-8")
    return len(order), missing


# --- re-scoring the first accuracy run ---------------------------------------------


@dataclass(frozen=True)
class Rescore:
    predictions: Path
    before: Scores
    after: Scores
    before_hindi: Scores
    after_hindi: Scores
    no_answer: int  # now scored, but the run has no AI answer for them (e.g. skip -> label)


def find_predictions(eval_dir: Path) -> Path | None:
    """The newest accuracy run in which the main provider labelled at least one comment."""
    for folder in sorted(eval_dir.glob(f"{FOLDER_PREFIX}*"), reverse=True):
        path = folder / "predictions.csv"
        try:
            with path.open(encoding="utf-8", newline="") as handle:
                if any(row.get("main") for row in csv.DictReader(handle)):
                    return path
        except OSError:
            continue
    return None


def rescore(
    predictions: Path, gold: Sequence[GoldComment], before: dict[str, str]
) -> Rescore:
    """The run's main-provider answers scored against the first labels (`before`) and the
    re-checked ones (`gold`). Skips and comments without an answer are left out."""
    with predictions.open(encoding="utf-8", newline="") as handle:
        answers = {row["comment_id"]: row.get("main") or "" for row in csv.DictReader(handle)}

    def pairs(label_of: Callable[[GoldComment], str], hindi: bool) -> list[tuple[str, str]]:
        return [
            (label_of(g), answers[g.comment_id])
            for g in gold
            if label_of(g) != SKIP and answers.get(g.comment_id)
            and (not hindi or g.language in HINDI_LANGUAGES)
        ]

    def old(g: GoldComment) -> str:
        return before.get(g.comment_id, g.label)

    def new(g: GoldComment) -> str:
        return g.label

    no_answer = sum(g.label != SKIP and not answers.get(g.comment_id) for g in gold)
    return Rescore(
        predictions,
        score(pairs(old, False)),
        score(pairs(new, False)),
        score(pairs(old, True)),
        score(pairs(new, True)),
        no_answer,
    )


# --- save --------------------------------------------------------------------------


@dataclass(frozen=True)
class RecheckResult:
    rechecked: int
    same: int
    changes: dict[tuple[str, str], int]  # (first label, new label) -> count
    not_in_sheet: int  # kept their label: text not found when the sheet was made
    rescored: Rescore | None
    problems: list[str]


def save(labels_path: Path, sheet_dir: Path, eval_dir: Path) -> RecheckResult:
    """Check the sheet; if every row has a valid label, store them with the first ones."""
    sheet = sheet_dir / "comments.csv"
    if not sheet.is_file():
        raise UsageError(f"no re-check sheet in {sheet_dir}. Run: python -m "
                         "launch_radar.recheck make")
    rows = read_sheet(sheet)
    missing_columns = [c for c in ("label", "comment_id") if rows and c not in rows[0]]
    if missing_columns:
        raise UsageError(f"comments.csv is missing column(s): {', '.join(missing_columns)}. "
                         "Run 'make' again")
    gold = load_gold(labels_path)
    known = {g.comment_id for g in gold}
    first = first_labels(labels_path)

    problems: list[str] = []
    new: dict[str, str] = {}
    seen: set[str] = set()
    for row_number, row in enumerate(rows, start=2):  # row 1 is the header
        cid = row["comment_id"]
        label = LABELS.get(row["label"].strip().lower())
        if cid not in known:
            problems.append(f"comments.csv row {row_number}: comment_id not in the answer key")
        elif cid in seen:
            problems.append(f"comments.csv row {row_number}: comment appears twice")
        elif not row["label"]:
            problems.append(f"comments.csv row {row_number}: no label yet")
        elif label is None:
            problems.append(f"comments.csv row {row_number}: '{row['label']}' is not a label")
        else:
            new[cid] = label
        seen.add(cid)
    if problems:
        return RecheckResult(0, 0, {}, 0, None, problems)

    write_csv(
        labels_path,
        SAVED_COLUMNS,
        [
            (g.comment_id, g.video_id, g.product, g.language, new.get(g.comment_id, g.label),
             first[g.comment_id])
            for g in gold
        ],
        excel=False,
    )
    changes = Counter(
        (first[cid], label) for cid, label in new.items() if label != first[cid]
    )
    predictions = find_predictions(eval_dir)
    rescored = rescore(predictions, load_gold(labels_path), first) if predictions else None
    return RecheckResult(
        len(new), len(new) - sum(changes.values()), dict(changes.most_common()),
        len(gold) - len(new), rescored, [],
    )


# --- command line ------------------------------------------------------------------


def _pct(s: Scores) -> str:
    return f"{s.accuracy * 100:.0f}% ({s.low * 100:.0f}-{s.high * 100:.0f}%, {s.n} comments)"


def main(
    argv: Sequence[str] | None = None,
    *,
    labels_path: Path = DEFAULT_LABELS,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    sheet_dir: Path = DEFAULT_SHEET_DIR,
    eval_dir: Path = DEFAULT_EVAL_DIR,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    parser = argparse.ArgumentParser(
        prog="python -m launch_radar.recheck",
        description="Blind re-check of the answer key (no AI calls).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make_cmd = commands.add_parser("make", help="write the re-check sheet")
    make_cmd.add_argument("--force", action="store_true", help="overwrite a labelled sheet")
    commands.add_parser("save", help="store the re-checked labels")
    args = parser.parse_args(argv)

    try:
        if args.command == "make":
            count, missing = make(
                labels_path, runs_dir, sheet_dir, clock(),
                refresh_dir=eval_dir / REFRESH_FOLDER, force=args.force,
            )
            print(f"Comments : {count} to re-check (new order, no old labels)", file=out)
            if missing:
                print(f"Note     : {len(missing)} not found in the run files; they keep "
                      "their label", file=out)
            print(f"Sheet    : {sheet_dir / 'comments.csv'}", file=out)
            print(f"Guide    : {GUIDE} (section 'Re-check')", file=out)
            return 0
        result = save(labels_path, sheet_dir, eval_dir)
    except UsageError as exc:
        print(f"Error: {exc}", file=err)
        return 2

    for problem in result.problems:
        print(problem, file=err)
    if result.problems:
        print(f"Nothing saved: fix the {len(result.problems)} row(s) above and run save again",
              file=err)
        return 1
    share = result.same / result.rechecked if result.rechecked else 0.0
    print(f"Re-checked : {result.rechecked}", file=out)
    print(f"Same       : {result.same} ({share * 100:.0f}% agreement with your first pass)",
          file=out)
    changed = ", ".join(f"{a}->{b} {n}" for (a, b), n in result.changes.items())
    print(f"Changed    : {sum(result.changes.values())}" + (f"  {changed}" if changed else ""),
          file=out)
    if result.not_in_sheet:
        print(f"Kept as is : {result.not_in_sheet} (text not found when the sheet was made)",
              file=out)
    print(f"Saved in   : {labels_path} (first labels kept in first_label)", file=out)
    r = result.rescored
    if r is None:
        print("Re-score   : no accuracy run with AI answers found in "
              f"{eval_dir} (run python -m launch_radar.evaluate)", file=out)
        return 0
    print(f"Re-score of {r.predictions.parent.name} (same AI answers, old key -> new key):",
          file=out)
    print(f"  overall  : {_pct(r.before)} -> {_pct(r.after)}", file=out)
    print(f"  Hindi    : {_pct(r.before_hindi)} -> {_pct(r.after_hindi)}", file=out)
    if r.no_answer:
        print(f"  note     : {r.no_answer} labelled comment(s) have no AI answer in that run",
              file=out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
