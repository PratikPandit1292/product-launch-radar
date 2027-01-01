"""M3 step 4: how often the LLM agrees with the hand-labelled answer key (NFR-10, D2).

Run by hand (it spends a few free LLM calls, about 2 per candidate):
    python -m launch_radar.evaluate                  # main (Gemini) and backup (Groq)
    python -m launch_radar.evaluate --only backup
    python -m launch_radar.evaluate --only main --prompt c2   # another comment prompt

The answer key is `eval/labels/comments.csv` (IDs and labels only). The comment text is
looked up again in the run files by comment ID, with the same preparation the answer key
was made from (`preprocess.prepare_run`), and in the files of `launch_radar.refresh`, which
fetches the texts again after the 30-day deletion. Comments labelled "skip" are not scored.

Each candidate labels the same comments with the normal `CommentClassifier` (prompt
`--prompt`, default `COMMENT_PROMPT_VERSION`), in batches per product, with the product
name but no video title (the answer key mixes many videos). There is no failover: each
provider is measured on its own.

Scores: accuracy with a 95% range (Wilson), macro F1, precision and recall per label and a
confusion table, for all comments, English, Hindi (hi + Hinglish), and each product.
NFR-10 needs at least 80% overall and 70% on Hindi.

Written to data/eval/accuracy-<UTC time>/:
- report.md: numbers only (no comment text), safe to copy into docs/.
- mistakes.md: every disagreement with its comment text, for a human look.
- predictions.csv: comment ID, answer key and each candidate's label.
data/ is gitignored, and these folders are deleted after 30 days (NFR-07).

Exit codes: 0 report written; 1 no candidate labelled anything; 2 used wrongly (no answer
key, missing key in .env, no run files with the answer key's comments).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from launch_radar import prompts
from launch_radar.cache import RETENTION_DAYS
from launch_radar.collector import DEFAULT_RUNS_DIR, slugify
from launch_radar.comments import (
    BATCH_SIZE,
    COMMENT_PROVIDERS,
    CommentClassifier,
    split_batches,
)
from launch_radar.compare import DEFAULT_EVAL_DIR, FOLDER_TIME_FORMAT, purge_old_evals
from launch_radar.config import Settings
from launch_radar.extract import ProviderChoice, make_client
from launch_radar.llm import LLMClient, LLMError, ProviderAuthError, ProviderExhaustedError
from launch_radar.preprocess import HINDI_LANGUAGES, clean_text, prepare_run

DEFAULT_LABELS = Path("eval/labels/comments.csv")
FOLDER_PREFIX = "accuracy-"
REFRESH_FOLDER = "refresh"  # inside the eval folder, written by launch_radar.refresh
SENTIMENTS = ("positive", "neutral", "negative")
SKIP = "skip"
OVERALL_BAR = 0.80  # NFR-10
HINDI_BAR = 0.70  # NFR-10, hi + Hinglish
Z_95 = 1.96

Verdict = Literal["pass", "borderline", "fail", "incomplete"]


class UsageError(Exception):
    """The command cannot run as asked (exit 2)."""


# --- the answer key ----------------------------------------------------------------


@dataclass(frozen=True)
class GoldComment:
    comment_id: str
    video_id: str
    product: str
    language: str
    label: str  # positive / neutral / negative / skip


@dataclass(frozen=True)
class GoldItem:
    gold: GoldComment
    text: str


def load_gold(path: Path) -> list[GoldComment]:
    """The answer key, in file order. Raises `UsageError` if it is missing or not valid."""
    if not path.is_file():
        raise UsageError(
            f"no answer key at {path}. Make one with: python -m launch_radar.goldset make"
        )
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    columns = ("comment_id", "video_id", "product", "language", "label")
    missing = [c for c in columns if rows and c not in rows[0]]
    if missing:
        raise UsageError(f"{path} is missing column(s): {', '.join(missing)}")
    gold: list[GoldComment] = []
    seen: set[str] = set()
    for line, row in enumerate(rows, start=2):
        item = GoldComment(*(str(row[c] or "").strip() for c in columns))
        if item.label not in (*SENTIMENTS, SKIP):
            raise UsageError(f"{path} line {line}: '{item.label}' is not a label")
        if not item.comment_id or item.comment_id in seen:
            raise UsageError(f"{path} line {line}: empty or repeated comment_id")
        seen.add(item.comment_id)
        gold.append(item)
    if not gold:
        raise UsageError(f"{path} has no labels")
    return gold


def all_texts(run: dict[str, Any]) -> dict[str, str]:
    """Comment ID -> cleaned text for every comment in a run file, with none left out for
    its language or merged as a copy (unlike `prepare_run`)."""
    texts: dict[str, str] = {}
    for video in run["videos"]:
        for comment in video["comments"]["comments"]:
            text = clean_text(str(comment["text"]))
            if text:
                texts[str(comment["comment_id"])] = text
    return texts


def purge_old_refreshes(refresh_dir: Path, now: datetime, days: int = RETENTION_DAYS) -> int:
    """Delete refreshed files fetched more than `days` ago, and unusable ones (NFR-07).
    Returns how many."""
    cutoff = now - timedelta(days=days)
    deleted = 0
    for path in refresh_dir.glob("*/*.json*"):
        try:
            if path.suffix == ".tmp":
                raise ValueError("leftover from an interrupted write")
            record = json.loads(path.read_text(encoding="utf-8"))
            expired = datetime.fromisoformat(record["summary"]["started_at"]) < cutoff
        except (OSError, ValueError, KeyError, TypeError):
            expired = True  # unusable, and may still hold YouTube data
        if expired:
            path.unlink()
            deleted += 1
    return deleted


def find_texts(
    gold: Sequence[GoldComment], runs_dir: Path, refresh_dir: Path | None = None
) -> tuple[list[GoldItem], list[GoldComment]]:
    """The prepared text of each answer-key comment, from the product's run files and the
    files of `launch_radar.refresh`, newest first whichever folder they are in. Returns the
    comments found (answer-key order) and the ones not found.

    Every comment in a refreshed file was asked for by ID, so its text is only cleaned:
    `prepare_run` could drop one whose language is now judged differently, or merge two."""
    texts: dict[str, str] = {}
    for product in sorted({g.product for g in gold}):
        wanted = {g.comment_id for g in gold if g.product == product}
        paths = [(path, False) for path in (runs_dir / slugify(product)).glob("*.json")]
        if refresh_dir is not None:
            paths += [(path, True) for path in (refresh_dir / slugify(product)).glob("*.json")]
        # Both kinds of file are named after their start time, so names sort by age.
        for path, refreshed in sorted(paths, key=lambda p: (p[0].name, p[1]), reverse=True):
            if wanted <= texts.keys():
                break
            try:
                run = json.loads(path.read_text(encoding="utf-8"))
                if refreshed:
                    prepared = all_texts(run)
                else:
                    prepared = {c.comment_id: c.text for c in prepare_run(run).comments}
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                continue  # not a readable run file: try the next one
            for comment_id, text in prepared.items():
                if comment_id in wanted:
                    texts.setdefault(comment_id, text)
    found = [GoldItem(g, texts[g.comment_id]) for g in gold if g.comment_id in texts]
    missing = [g for g in gold if g.comment_id not in texts]
    return found, missing


# --- asking one candidate ----------------------------------------------------------


@dataclass(frozen=True)
class CandidateResult:
    role: str  # main / backup
    name: str  # provider, model and settings
    asked: int  # comments sent
    predictions: dict[str, str]  # comment ID -> sentiment
    errors: list[str]
    stopped: str  # why the provider could not be used any more ("" if it could)
    calls: int
    seconds: float

    @property
    def complete(self) -> bool:
        return len(self.predictions) == self.asked


def label_gold(
    classifier: CommentClassifier,
    items: Sequence[GoldItem],
    *,
    role: str,
    name: str,
    batch_size: int = BATCH_SIZE,
    timer: Callable[[], float] = time.monotonic,
    progress: Callable[[str], None] = lambda line: None,
) -> CandidateResult:
    """Have one candidate label every item, batched per product. A failed batch is
    recorded and the rest go on; a used-up limit or rejected key stops this candidate."""
    began = timer()
    predictions: dict[str, str] = {}
    errors: list[str] = []
    stopped = ""
    calls = 0
    for product in sorted({i.gold.product for i in items}):
        group = [i for i in items if i.gold.product == product]
        for number, batch in enumerate(split_batches(group, batch_size), start=1):
            label = f"{role}: {product} batch {number} ({len(batch)} comments)"
            if stopped:
                continue
            try:
                outcome = classifier.classify(
                    f"answer-key:{slugify(product)}:{number}",
                    [i.text for i in batch],
                    product=product,
                    title="",
                )
            except (ProviderExhaustedError, ProviderAuthError) as exc:
                stopped = str(exc)
                errors.append(f"{label}: {exc}")
                progress(f"{label}: stopped ({exc})")
                continue
            except LLMError as exc:
                errors.append(f"{label}: {exc}")
                progress(f"{label}: failed ({exc})")
                continue
            calls += len(outcome.replies)
            for item, answer in zip(batch, outcome.labels, strict=True):
                predictions[item.gold.comment_id] = answer.sentiment
            progress(f"{label}: done in {len(outcome.replies)} call(s)")
    return CandidateResult(
        role, name, len(items), predictions, errors, stopped, calls,
        round(timer() - began, 1),
    )


# --- scores ------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassScore:
    precision: float
    recall: float
    f1: float
    in_key: int  # how often the answer key says this label
    predicted: int  # how often the candidate said it


@dataclass(frozen=True)
class Scores:
    n: int
    correct: int
    accuracy: float
    low: float
    high: float
    macro_f1: float
    per_class: dict[str, ClassScore]
    confusion: dict[str, dict[str, int]]  # answer key -> candidate -> count


def wilson(correct: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """The 95% range of a share measured on n items (Wilson score interval). With 93
    comments it is about 8 points either side, so small differences are not real."""
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _ratio(a: int, b: int) -> float:
    return a / b if b else 0.0


def score(pairs: Sequence[tuple[str, str]]) -> Scores:
    """Scores for (answer key, candidate) label pairs. Macro F1 averages the labels that
    appear on either side, so a label nobody used does not count as 0."""
    n = len(pairs)
    correct = sum(gold == said for gold, said in pairs)
    confusion = {g: {s: 0 for s in SENTIMENTS} for g in SENTIMENTS}
    for gold, said in pairs:
        confusion[gold][said] += 1
    per_class: dict[str, ClassScore] = {}
    for label in SENTIMENTS:
        hits = confusion[label][label]
        in_key = sum(confusion[label].values())
        predicted = sum(confusion[g][label] for g in SENTIMENTS)
        precision, recall = _ratio(hits, predicted), _ratio(hits, in_key)
        f1 = _ratio(2 * hits, in_key + predicted)
        per_class[label] = ClassScore(precision, recall, f1, in_key, predicted)
    used = [c for c in per_class.values() if c.in_key or c.predicted]
    macro_f1 = sum(c.f1 for c in used) / len(used) if used else 0.0
    low, high = wilson(correct, n)
    return Scores(n, correct, _ratio(correct, n), low, high, macro_f1, per_class, confusion)


Group = tuple[str, Callable[[GoldComment], bool]]


def groups(items: Sequence[GoldItem]) -> list[Group]:
    """All, English, Hindi (NFR-10's two bars), the two kinds of Hindi, then each product."""
    fixed: list[Group] = [
        ("All", lambda g: True),
        ("English", lambda g: g.language == "en"),
        ("Hindi (hi + Hinglish)", lambda g: g.language in HINDI_LANGUAGES),
        ("Hinglish", lambda g: g.language == "hinglish"),
        ("Hindi in Devanagari", lambda g: g.language == "hi"),
    ]
    products = sorted({i.gold.product for i in items})
    return fixed + [(p, _product_is(p)) for p in products]


def _product_is(product: str) -> Callable[[GoldComment], bool]:
    return lambda g: g.product == product


def group_scores(
    items: Sequence[GoldItem], result: CandidateResult, keep: Callable[[GoldComment], bool]
) -> Scores:
    return score(
        [
            (i.gold.label, result.predictions[i.gold.comment_id])
            for i in items
            if keep(i.gold) and i.gold.comment_id in result.predictions
        ]
    )


def verdict(scores: Scores, bar: float, *, complete: bool) -> Verdict:
    """pass: at or above the bar. borderline: below it, but the bar is inside the 95%
    range (counts as a pass that needs more labels). fail: the whole range is below."""
    if not complete:
        return "incomplete"
    if scores.accuracy >= bar:
        return "pass"
    return "borderline" if scores.high >= bar else "fail"


def nfr10(overall: Verdict, hindi: Verdict) -> str:
    both = (overall, hindi)
    if "incomplete" in both:
        return "unknown (not every comment was labelled)"
    if "fail" in both:
        return "not met"
    if "borderline" in both:
        return "met, but close: needs more labels to be sure"
    return "met"


# --- writing -----------------------------------------------------------------------


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def _range(scores: Scores) -> str:
    return f"{scores.low * 100:.0f}–{scores.high * 100:.0f}%"


def _verdicts(items: Sequence[GoldItem], result: CandidateResult) -> tuple[Scores, Scores]:
    overall = group_scores(items, result, lambda g: True)
    hindi = group_scores(items, result, lambda g: g.language in HINDI_LANGUAGES)
    return overall, hindi


def render_report(
    items: Sequence[GoldItem],
    gold: Sequence[GoldComment],
    missing: Sequence[GoldComment],
    results: Sequence[CandidateResult],
    created: datetime,
    prompt_version: str = prompts.COMMENT_PROMPT_VERSION,
) -> str:
    """Numbers only: never any comment text (a test checks this)."""
    skipped = sum(g.label == SKIP for g in gold)
    english = sum(i.gold.language == "en" for i in items)
    hindi = sum(i.gold.language in HINDI_LANGUAGES for i in items)
    lines = [
        "# Comment accuracy against the answer key (M3 step 4)",
        "",
        f"- Made: {created:%Y-%m-%d %H:%M} UTC, comment prompt "
        f"`{prompt_version}`, batches per product, no video title.",
        f"- Answer key: {len(gold)} comments, {skipped} marked skip, "
        f"{len(items)} scored ({english} English, {hindi} Hindi)."
        + (f" {len(missing)} not found in the run files and left out." if missing else ""),
        f"- NFR-10 bars: at least {_pct(OVERALL_BAR)} overall and {_pct(HINDI_BAR)} on Hindi "
        "(hi + Hinglish). The range is the 95% Wilson interval: the true accuracy is very "
        "likely inside it.",
        "- Verdict per bar: **pass** at or above the bar; **borderline** below it but the bar "
        "is inside the range (needs more labels); **fail** the whole range is below.",
        "",
        "## Verdict",
        "",
        "| Candidate | Labelled | Overall | Hindi | NFR-10 |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        overall, hindi_scores = _verdicts(items, r)
        v_all = verdict(overall, OVERALL_BAR, complete=r.complete)
        v_hi = verdict(hindi_scores, HINDI_BAR, complete=r.complete)
        lines.append(
            f"| {r.role}: {r.name} | {len(r.predictions)} of {r.asked} "
            f"| {_pct(overall.accuracy)} ({_range(overall)}) {v_all} "
            f"| {_pct(hindi_scores.accuracy)} ({_range(hindi_scores)}) {v_hi} "
            f"| {nfr10(v_all, v_hi)} |"
        )
    if len(results) == 2:
        a, b = results
        both = [i for i in items if i.gold.comment_id in a.predictions
                and i.gold.comment_id in b.predictions]
        same = sum(a.predictions[i.gold.comment_id] == b.predictions[i.gold.comment_id]
                   for i in both)
        lines += ["", f"The two candidates gave the same label to {same} of {len(both)} "
                      "comments."]

    for r in results:
        lines += [
            "",
            f"## {r.role}: {r.name}",
            "",
            f"Labelled {len(r.predictions)} of {r.asked} comments in {r.calls} call(s), "
            f"{r.seconds:.0f} s.",
        ]
        if r.stopped:
            lines.append(f"Stopped early: {r.stopped}")
        for error in r.errors:
            lines.append(f"- Problem: {error}")
        lines += [
            "",
            "| Group | Comments | Correct | Accuracy | 95% range | Macro F1 |",
            "|---|---|---|---|---|---|",
        ]
        for name, keep in groups(items):
            s = group_scores(items, r, keep)
            if s.n:
                lines.append(
                    f"| {name} | {s.n} | {s.correct} | {_pct(s.accuracy)} | {_range(s)} "
                    f"| {s.macro_f1:.2f} |"
                )
        overall = group_scores(items, r, lambda g: True)
        lines += [
            "",
            "Per label (all comments):",
            "",
            "| Label | Precision | Recall | F1 | In answer key | AI said |",
            "|---|---|---|---|---|---|",
        ]
        for label, c in overall.per_class.items():
            lines.append(
                f"| {label} | {_pct(c.precision)} | {_pct(c.recall)} | {c.f1:.2f} "
                f"| {c.in_key} | {c.predicted} |"
            )
        lines += [
            "",
            "Confusion (rows: answer key, columns: AI):",
            "",
            "| Answer key \\ AI | " + " | ".join(SENTIMENTS) + " |",
            "|---" * (len(SENTIMENTS) + 1) + "|",
        ]
        for gold_label in SENTIMENTS:
            row = overall.confusion[gold_label]
            lines.append(f"| {gold_label} | " + " | ".join(str(row[s]) for s in SENTIMENTS)
                         + " |")
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def render_mistakes(items: Sequence[GoldItem], results: Sequence[CandidateResult]) -> str:
    """Every comment where a candidate disagrees with the answer key or gave no label.
    Holds YouTube text: stays in data/ (NFR-07)."""
    lines = [
        "# Disagreements with the answer key",
        "",
        "Holds YouTube comment text: never copy it into docs/ or commit it. "
        "This folder is deleted after 30 days.",
        "",
        "| # | Product | Language | Answer key | "
        + " | ".join(r.role for r in results) + " | Comment |",
        "|---" * (5 + len(results)) + "|",
    ]
    shown = 0
    for number, item in enumerate(items, start=1):
        said = [r.predictions.get(item.gold.comment_id, "(none)") for r in results]
        if all(s == item.gold.label for s in said):
            continue
        shown += 1
        marked = [s if s == item.gold.label else f"**{s}**" for s in said]
        lines.append(
            f"| {number} | {item.gold.product} | {item.gold.language} | {item.gold.label} | "
            + " | ".join(marked) + f" | {_cell(item.text)} |"
        )
    lines += ["", f"{shown} of {len(items)} comments shown."]
    return "\n".join(lines) + "\n"


def write_predictions(
    path: Path, items: Sequence[GoldItem], results: Sequence[CandidateResult]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["comment_id", "product", "language", "answer_key", *(r.role for r in results)]
        )
        for item in items:
            g = item.gold
            writer.writerow(
                [g.comment_id, g.product, g.language, g.label,
                 *(r.predictions.get(g.comment_id, "") for r in results)]
            )


@dataclass(frozen=True)
class OutputPaths:
    folder: Path
    report: Path
    mistakes: Path
    predictions: Path


def write_outputs(
    eval_dir: Path,
    items: Sequence[GoldItem],
    gold: Sequence[GoldComment],
    missing: Sequence[GoldComment],
    results: Sequence[CandidateResult],
    created: datetime,
    prompt_version: str = prompts.COMMENT_PROMPT_VERSION,
) -> OutputPaths:
    folder = eval_dir / f"{FOLDER_PREFIX}{created:{FOLDER_TIME_FORMAT}}"
    folder.mkdir(parents=True, exist_ok=True)
    paths = OutputPaths(
        folder, folder / "report.md", folder / "mistakes.md", folder / "predictions.csv"
    )
    paths.report.write_text(
        render_report(items, gold, missing, results, created, prompt_version),
        encoding="utf-8"
    )
    paths.mistakes.write_text(render_mistakes(items, results), encoding="utf-8")
    write_predictions(paths.predictions, items, results)
    return paths


# --- command line ------------------------------------------------------------------

ClientFactory = Callable[[ProviderChoice, Settings], LLMClient]


def describe(choice: ProviderChoice) -> str:
    thinking = f", thinking {choice.thinking_level}" if choice.thinking_level else ""
    reasoning = f", reasoning {choice.reasoning_effort}" if choice.reasoning_effort else ""
    return f"{choice.provider} {choice.model}{thinking}{reasoning}"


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
    parser = argparse.ArgumentParser(
        prog="python -m launch_radar.evaluate",
        description="Score the LLM's comment labels against the answer key (spends free calls).",
    )
    parser.add_argument("--only", choices=("main", "backup"), help="test one provider only")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="answer key CSV")
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS_DIR, help="run files folder")
    parser.add_argument("--out", type=Path, default=DEFAULT_EVAL_DIR, help="where to write")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--prompt",
        choices=prompts.COMMENT_PROMPT_VERSIONS,
        default=prompts.COMMENT_PROMPT_VERSION,
        help=f"comment prompt version (default {prompts.COMMENT_PROMPT_VERSION})",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        out("--batch-size must be at least 1")
        return 2

    try:
        gold = load_gold(args.labels)
    except UsageError as exc:
        out(f"Error: {exc}")
        return 2
    choices = [c for c in COMMENT_PROVIDERS if args.only in (None, c.role)]
    settings = settings or Settings.from_env()
    keys = {"gemini": settings.gemini_api_key, "groq": settings.groq_api_key}
    missing_keys = sorted(
        {f"{c.provider.upper()}_API_KEY" for c in choices if not keys[c.provider]}
    )
    if missing_keys:
        out(f"Missing in .env: {', '.join(missing_keys)} (or use --only)")
        return 2

    now = clock()
    for folder in purge_old_evals(args.out, now, prefix=FOLDER_PREFIX):
        out(f"Deleted old accuracy folder {folder}")
    refresh_dir = args.out / REFRESH_FOLDER
    purge_old_refreshes(refresh_dir, now)
    scored = [g for g in gold if g.label != SKIP]
    items, missing = find_texts(scored, args.runs, refresh_dir)
    counts = Counter(g.label for g in gold)
    out(f"Answer key: {len(gold)} comments ({counts[SKIP]} skip), {len(items)} to score")
    if missing:
        out(f"Note: {len(missing)} comment(s) not found in {args.runs} (run files expired?). "
            "Fetch them again with: python -m launch_radar.refresh")
    if not items:
        out(f"Error: none of the answer key's comments are in the run files in {args.runs}. "
            "Fetch them again with: python -m launch_radar.refresh")
        return 2

    results = []
    for choice in choices:
        out(f"--- {choice.role}: {describe(choice)}, prompt {args.prompt} ---")
        classifier = CommentClassifier(
            client_factory(choice, settings), timer=timer, sleep=sleep,
            prompt_version=args.prompt,
        )
        results.append(
            label_gold(
                classifier, items, role=choice.role, name=describe(choice),
                batch_size=args.batch_size, timer=timer, progress=out,
            )
        )
    paths = write_outputs(args.out, items, gold, missing, results, now, args.prompt)
    for r in results:
        overall, hindi = _verdicts(items, r)
        v_all = verdict(overall, OVERALL_BAR, complete=r.complete)
        v_hi = verdict(hindi, HINDI_BAR, complete=r.complete)
        out(
            f"{r.role}: overall {_pct(overall.accuracy)} ({v_all}), "
            f"Hindi {_pct(hindi.accuracy)} ({v_hi}) -> NFR-10 {nfr10(v_all, v_hi)}"
        )
    out(f"Report (numbers only): {paths.report}")
    out(f"Disagreements (for your look): {paths.mistakes}")
    return 0 if any(r.predictions for r in results) else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
