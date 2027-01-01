"""M3 step 3: the LLM labels every comment (FR-14).

For each video of a run: take its comments as `preprocess.prepare_run()` leaves them
(English and Hindi only, copy-paste spam removed), split them into batches of up to 50, have
the LLM label each numbered comment (sentiment, up to 3 topics, an optional red flag), and
save the labels.

- Since M4 step 2 (ADR-0003) the run comes from PostgreSQL (or from a run file) and labels go
  to PostgreSQL, which also decides what is already done. Each video is saved there first,
  then copied to `data/extractions/<product>/<video_id>.comments.json`, because topics, totals
  and the report still read those files. A database error stops the run; finished videos stay
  saved.
- No evidence quote is asked for: the comment itself is the evidence, and reports link to
  it (FR-22).
- Comments already labelled with the current comment prompt are skipped one by one, so a
  later run with new comments only sends the new ones (idempotent). Only new labels are
  saved to the database, so older ones keep their real date for the 30-day deletion.
- Providers and failover follow ADR-0004 (`llm.Failover`); one failed batch is logged and
  never stops the run (NFR-04).
- The JSON copies hold comment text, so they are purged after 30 days like the others, and
  so are the database rows (NFR-07).
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, TypeVar

from launch_radar import prompts
from launch_radar.collector import slugify
from launch_radar.config import Settings
from launch_radar.extract import (
    COMMENT_BACKUP,
    DEFAULT_EXTRACTIONS_DIR,
    MAIN,
    ProviderChoice,
    available_providers,
    make_client,
    purge_old_extractions,
    read_run_file,
    run_parts,
    write_json,
)
from launch_radar.extraction import (
    CommentLabel,
    comment_batch_json_schema,
    parse_comment_batch,
)
from launch_radar.llm import (
    MAX_FORMAT_RETRIES,
    AllProvidersDownError,
    Failover,
    LLMClient,
    LLMError,
    LLMReply,
    Pacer,
    ask_until_valid,
)
from launch_radar.preprocess import PreparedComment, prepare_run

logger = logging.getLogger(__name__)

BATCH_SIZE = 50
COMMENTS_SCHEMA_VERSION = 1
FILE_SUFFIX = ".comments.json"

T = TypeVar("T")
# Groq thinks less for comments, so a 50-comment answer is not cut off (M3 step 5).
COMMENT_PROVIDERS: tuple[ProviderChoice, ...] = (MAIN, COMMENT_BACKUP)


# --- one provider ------------------------------------------------------------------


@dataclass(frozen=True)
class ClassifyOutcome:
    labels: list[CommentLabel]  # in comment order (n = 1, 2, ...)
    replies: tuple[LLMReply, ...]

    @property
    def model(self) -> str:
        last = self.replies[-1]
        return f"{last.provider}:{last.model}"


class CommentClassifier:
    """Labels one batch of comments with one provider (FR-14)."""

    def __init__(
        self,
        client: LLMClient,
        *,
        pacer: Pacer | None = None,
        timer: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
        max_format_retries: int = MAX_FORMAT_RETRIES,
        prompt_version: str = prompts.COMMENT_PROMPT_VERSION,
    ) -> None:
        self._client = client
        self._pacer = pacer or Pacer(client.min_interval_s, timer=timer, sleep=sleep)
        self._sleep = sleep
        self._jitter = jitter
        self._max_format_retries = max_format_retries
        self._schema = comment_batch_json_schema()
        self._system = prompts.build_comment_system_prompt(self._schema, prompt_version)

    def classify(
        self, source_id: str, texts: Sequence[str], *, product: str, title: str
    ) -> ClassifyOutcome:
        user = prompts.build_comment_user_prompt(texts, product=product, title=title)
        batch, replies = ask_until_valid(
            self._client,
            self._system,
            self._schema,
            user,
            lambda answer: parse_comment_batch(answer, len(texts)),
            source_id=source_id,
            pacer=self._pacer,
            sleep=self._sleep,
            jitter=self._jitter,
            max_format_retries=self._max_format_retries,
        )
        return ClassifyOutcome(list(batch.items), replies)


# --- reading a run -----------------------------------------------------------------


@dataclass(frozen=True)
class RunComments:
    product: str
    run_path: Path  # may not exist when the run came from the database
    by_video: dict[str, list[PreparedComment]]  # run order
    titles: dict[str, str]
    prep_counts: dict[str, int]


def load_run_comments(path: Path) -> RunComments:
    """`run_comments_from_record` for a run file. Raises `ValueError` if it is not readable."""
    return run_comments_from_record(read_run_file(path), path)


def run_comments_from_record(record: dict[str, Any], run_path: Path) -> RunComments:
    """The prepared comments of one run, per video.

    `record` has the run file's shape (`Store.load_run` returns it too). Raises `ValueError`
    if it is not a run.
    """
    product, records = run_parts(record, run_path)
    prepared = prepare_run(record)
    by_video: dict[str, list[PreparedComment]] = {}
    for comment in prepared.comments:
        by_video.setdefault(comment.video_id, []).append(comment)
    titles = {
        str((r.get("details") or {}).get("video_id") or ""): str(
            (r.get("details") or {}).get("title") or ""
        )
        for r in records
    }
    return RunComments(product, run_path, by_video, titles, prepared.counts)


# --- batches and saved rows --------------------------------------------------------


def split_batches(items: Sequence[T], size: int = BATCH_SIZE) -> list[list[T]]:
    """Split into as few batches as possible, of nearly equal size (100 -> 50 + 50,
    101 -> 34 + 34 + 33), so no batch is a tiny leftover."""
    if size < 1:
        raise ValueError("size must be at least 1")
    if not items:
        return []
    count = math.ceil(len(items) / size)
    base, extra = divmod(len(items), count)
    batches: list[list[T]] = []
    start = 0
    for i in range(count):
        end = start + base + (1 if i < extra else 0)
        batches.append(list(items[start:end]))
        start = end
    return batches


def comment_row(
    comment: PreparedComment,
    label: CommentLabel | None = None,
    *,
    model: str = "",
    error: str = "",
) -> dict[str, Any]:
    return {
        "comment_id": comment.comment_id,
        "text": comment.text,
        "language": comment.language,
        "like_count": comment.like_count,
        "published_at": comment.published_at,
        "copies": comment.copies,
        "status": "ok" if label is not None else "failed",
        "sentiment": None if label is None else label.sentiment,
        "aspects": [] if label is None else [a.model_dump() for a in label.aspects],
        "red_flag": None if label is None else label.red_flag,
        "model": model,
        "error": error,
    }


def finished_comments(extractions: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Rows already labelled with the current comment prompt, by comment ID."""
    return {
        str(row["comment_id"]): row
        for record in extractions
        if record["source_type"] == "comments"
        for row in record["comments"]
        if row["status"] == "ok" and row["prompt_version"] == prompts.COMMENT_PROMPT_VERSION
    }


def done_row(row: dict[str, Any], comment: PreparedComment) -> dict[str, Any]:
    """A row from the database in the JSON copy's shape. The text comes from the run, because
    the database has none for a comment it does not hold (an old `--run` file, or purged)."""
    kept = {name: value for name, value in row.items() if name != "prompt_version"}
    return {**kept, "text": comment.text}


# --- one run -----------------------------------------------------------------------


class CommentStore(Protocol):
    """The part of `db.store.Store` a comment run uses."""

    def load_extractions(self, product: str) -> list[dict[str, Any]]: ...

    def save_comment_labels(self, record: dict[str, Any]) -> int: ...

    def purge(self, now: datetime) -> dict[str, int]: ...


@dataclass(frozen=True)
class CommentSummary:
    product: str
    run_path: Path
    out_dir: Path
    counts: dict[str, int]
    batches_by_model: dict[str, int]
    failed: list[str]
    stopped: str
    seconds: float


class CommentRunner:
    def __init__(
        self,
        classifiers: Sequence[tuple[str, CommentClassifier]],
        *,
        store: CommentStore,
        out_dir: Path = DEFAULT_EXTRACTIONS_DIR,
        batch_size: int = BATCH_SIZE,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        timer: Callable[[], float] = time.monotonic,
        progress: Callable[[str], None] = lambda line: None,
    ) -> None:
        self._failover = Failover(classifiers)
        self._store = store
        self._out_dir = out_dir
        self._batch_size = batch_size
        self._clock = clock
        self._timer = timer
        self._progress = progress

    def run(
        self, source: RunComments, *, limit: int | None = None, redo: bool = False
    ) -> CommentSummary:
        began = self._timer()
        counts: Counter[str] = Counter(
            {f"prep_{k}": v for k, v in source.prep_counts.items()}
        )
        now = self._clock()
        counts["files_purged"] = purge_old_extractions(self._out_dir, now)
        counts["db_rows_purged"] = sum(self._store.purge(now).values())
        labelled = (
            {} if redo else finished_comments(self._store.load_extractions(source.product))
        )
        folder = self._out_dir / slugify(source.product)
        by_model: Counter[str] = Counter()
        failed: list[str] = []
        stopped = ""

        video_ids = list(source.by_video)
        if limit is not None:
            video_ids = video_ids[:limit]
        for number, video_id in enumerate(video_ids, start=1):
            comments = source.by_video[video_id]
            label = f"[{number}/{len(video_ids)}] {video_id}"
            if stopped:
                counts["videos_not_done"] += 1
                continue
            done = {
                c.comment_id: done_row(labelled[c.comment_id], c)
                for c in comments
                if c.comment_id in labelled
            }
            todo = [c for c in comments if c.comment_id not in done]
            counts["comments_already_done"] += len(comments) - len(todo)
            if not todo:
                counts["videos_already_done"] += 1
                self._progress(f"{label}: already done ({len(comments)} comments)")
                continue

            new_rows: dict[str, dict[str, Any]] = {}
            for batch in split_batches(todo, self._batch_size):
                if stopped:
                    new_rows.update(
                        {c.comment_id: comment_row(c, error=f"not done: {stopped}")
                         for c in batch}
                    )
                    continue
                try:
                    outcome = self._classify(source, video_id, batch)
                except AllProvidersDownError as exc:
                    stopped = str(exc)
                    new_rows.update(
                        {c.comment_id: comment_row(c, error=f"not done: {stopped}")
                         for c in batch}
                    )
                    continue
                except LLMError as exc:
                    counts["batches_failed"] += 1
                    failed.append(f"{video_id} ({len(batch)} comments): {exc}")
                    logger.warning("%s: a batch of %d failed: %s", video_id, len(batch), exc)
                    new_rows.update({c.comment_id: comment_row(c, error=str(exc)) for c in batch})
                    continue
                counts["batches_ok"] += 1
                by_model[outcome.model] += 1
                for comment, item in zip(batch, outcome.labels, strict=True):
                    new_rows[comment.comment_id] = comment_row(comment, item, model=outcome.model)

            rows = [done.get(c.comment_id) or new_rows[c.comment_id] for c in comments]
            ok = sum(r["status"] == "ok" for r in rows)
            new_ok = sum(r["status"] == "ok" for r in new_rows.values())
            if new_ok == 0 and stopped and not done:
                counts["videos_not_done"] += 1  # nothing to save; the next run tries again
                self._progress(f"{label}: not done ({stopped})")
                continue
            status = "ok" if ok == len(rows) else ("partial" if ok else "failed")
            record = self._record(source, video_id, rows, status)
            self._store.save_comment_labels({**record, "comments": list(new_rows.values())})
            write_json(folder / f"{video_id}{FILE_SUFFIX}", record)
            counts[f"videos_{status}"] += 1
            counts["comments_sent"] += len(todo)
            counts["comments_ok"] += new_ok
            counts["comments_failed"] += len(todo) - new_ok
            for row in new_rows.values():
                if row["status"] == "ok":
                    counts[f"sentiment_{row['sentiment']}"] += 1
                    counts["red_flags"] += row["red_flag"] is not None
            self._progress(
                f"{label}: {status}, {new_ok}/{len(todo)} new comments labelled"
                + (f", {len(comments) - len(todo)} already done" if done else "")
            )

        return CommentSummary(
            product=source.product,
            run_path=source.run_path,
            out_dir=folder,
            counts=dict(counts),
            batches_by_model=dict(by_model),
            failed=failed,
            stopped=stopped,
            seconds=round(self._timer() - began, 1),
        )

    def _classify(
        self, source: RunComments, video_id: str, batch: Sequence[PreparedComment]
    ) -> ClassifyOutcome:
        texts = [c.text for c in batch]
        return self._failover.call(
            video_id,
            lambda classifier: classifier.classify(
                video_id, texts, product=source.product, title=source.titles.get(video_id, "")
            ),
        )

    def _record(
        self, source: RunComments, video_id: str, rows: list[dict[str, Any]], status: str
    ) -> dict[str, Any]:
        return {
            "schema": COMMENTS_SCHEMA_VERSION,
            "source_type": "comments",
            "video_id": video_id,
            "product": source.product,
            "title": source.titles.get(video_id, ""),
            "run_file": source.run_path.as_posix(),
            "prompt_version": prompts.COMMENT_PROMPT_VERSION,
            "created_at": self._clock().isoformat(),
            "status": status,
            "comments": rows,
        }


def default_comment_runner(
    settings: Settings, progress: Callable[[str], None], store: CommentStore
) -> CommentRunner:
    classifiers = [
        (choice.provider, CommentClassifier(make_client(choice, settings)))
        for choice in available_providers(settings, COMMENT_PROVIDERS)
    ]
    return CommentRunner(classifiers, store=store, progress=progress)
