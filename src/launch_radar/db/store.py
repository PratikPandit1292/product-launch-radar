"""Saving and loading everything the pipeline keeps, in PostgreSQL (ADR-0003, M4 step 2).

The store takes and returns the same records as the JSON files it replaced (a run, an
extraction, a topic mapping, a report card), so the steps around it needed few changes.
Each `save_*` is one transaction, and saving the same thing twice changes nothing.

Rules kept here:
- Newer data replaces older data, never the other way round, and a transcript or comments
  that could not be fetched this time never replace the ones already saved.
- `fetched_at` is the real time of fetching, so the 30-day deletion (NFR-07) stays right.
- A label stores no comment text: the text is joined in, and is gone once it is purged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from sqlalchemy import Connection, Engine, and_, cast, delete, func, select, update
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.exc import OperationalError

from launch_radar.cache import RETENTION_DAYS
from launch_radar.config import Settings
from launch_radar.daily import Done
from launch_radar.db import (
    DatabaseError,
    DatabaseUnavailableError,
    connect,
    require_up_to_date,
    safe_url,
    transaction,
)
from launch_radar.db.models import (
    AspectScore,
    Comment,
    Extraction,
    Product,
    Run,
    TopicCard,
    TopicMapRow,
    Transcript,
    Video,
)
from launch_radar.naming import slugify
from launch_radar.preprocess import clean_text, detect_language, sponsor_hint
from launch_radar.window import WatchedProduct, Window

Record = dict[str, Any]
# When a video's "comments" or "transcript" was fetched, by (kind, video ID). Anything not
# listed was fetched by the run itself.
FetchTimes = Mapping[tuple[str, str], datetime]


def parse_time(value: Any) -> datetime | None:
    """A saved or YouTube time ('2026-10-14T08:00:00Z'), or None if it is not one."""
    try:
        time = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return time if time.tzinfo else time.replace(tzinfo=UTC)


def _required_time(value: Any) -> datetime:
    time = parse_time(value)
    if time is None:
        raise ValueError(f"not a time: {value!r}")
    return time


def _iso(time: datetime) -> str:
    return time.astimezone(UTC).isoformat()


def _youtube_time(time: datetime | None) -> str:
    return "" if time is None else time.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _storable(value: Any) -> Any:
    """PostgreSQL refuses the NUL character in text, so it is removed."""
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, Mapping):
        return {k: _storable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_storable(v) for v in value]
    return value


def _quality(comments_status: str, has_transcript: bool) -> str:
    """The same grades as `collector.grade()` (FR-07)."""
    parts = (comments_status == "ok") + has_transcript
    return ("metadata_only", "partial", "full")[parts]


RUN_LOCK = 28_2027  # any fixed number: it names the lock of `launch-radar run`

# Runs of a watched product inside its window; the collector marks them in the counts.
_MONITORING = Run.stats["counts"]["monitoring_run"].as_integer() == 1


@dataclass(frozen=True)
class KnownVideo:
    """What an incremental run needs to know about a video it already has (FR-06)."""

    comment_count: int
    comments_failed: bool
    transcript_failed: bool


@dataclass(frozen=True)
class Progress:
    """How far the monitoring of a product has come."""

    last_run: datetime | None  # the start of its newest good monitoring run
    videos: dict[str, KnownVideo]


@dataclass(frozen=True)
class RunInfo:
    """One line of the run history. A `running` run that is long over was killed."""

    started_at: datetime
    finished_at: datetime | None
    status: str
    search_calls: int
    units: int
    videos: int
    comments: int
    error: str


class Store:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    @contextmanager
    def _begin(self) -> Iterator[Connection]:
        with transaction(self._engine) as connection:
            yield connection

    # --- products ------------------------------------------------------------

    @staticmethod
    def _product_id(db: Connection, product: str) -> int | None:
        return db.scalar(select(Product.id).where(Product.slug == slugify(product)))

    def _ensure_product(self, db: Connection, product: str) -> int:
        db.execute(
            insert(Product)
            .values(slug=slugify(product), name=product, keywords=[])
            .on_conflict_do_nothing(index_elements=[Product.slug])
        )
        found = self._product_id(db, product)
        assert found is not None  # inserted just above
        return found

    def watch_product(
        self, product: str, window: Window, keywords: Sequence[str] = ()
    ) -> WatchedProduct:
        """Save the product's monitoring window (FR-01) and make it active. Without new
        keywords, the saved ones stay."""
        values: Record = {"launch_date": window.start, "window_start": window.start,
                          "window_end": window.end, "status": "active"}
        if keywords:
            values["keywords"] = list(keywords)
        with self._begin() as db:
            product_id = self._ensure_product(db, product)
            db.execute(update(Product).where(Product.id == product_id).values(**values))
        saved = self.load_product(product)
        assert saved is not None  # saved just above
        return saved

    def complete_product(self, product: str) -> None:
        """Mark a product whose window is over (FR-21)."""
        with self._begin() as db:
            db.execute(update(Product).where(Product.slug == slugify(product)).values(
                status="completed"))

    def load_product(self, product: str) -> WatchedProduct | None:
        slug = slugify(product)
        return next((p for s, p in self._products() if s == slug), None)

    def load_products(self) -> list[WatchedProduct]:
        """Every product, in the order they were added."""
        return [product for _, product in self._products()]

    def _products(self) -> list[tuple[str, WatchedProduct]]:
        with self._begin() as db:
            rows = db.execute(select(Product.__table__).order_by(Product.id)).all()
        return [
            (row.slug, WatchedProduct(
                row.name, tuple(str(k) for k in row.keywords),
                Window(row.window_start, row.window_end)
                if row.window_start is not None and row.window_end is not None else None,
                row.status == "completed"))
            for row in rows
        ]

    # --- the run history --------------------------------------------------------

    def start_run(
        self, product: str, started_at: datetime, *, search_calls: int, units: int
    ) -> None:
        """Write a run down before it starts, with the most quota it may use."""
        with self._begin() as db:
            db.execute(insert(Run).values(
                product_id=self._ensure_product(db, product), started_at=started_at,
                status="running", search_calls_used=search_calls, units_used=units, stats={}))

    def fail_run(
        self, product: str, started_at: datetime, finished_at: datetime, reason: str, *,
        search_calls: int, units: int,
    ) -> None:
        """Close a started run that failed, with the quota it really used."""
        with self._begin() as db:
            db.execute(
                update(Run)
                .where(Run.product_id == self._ensure_product(db, product),
                       Run.started_at == started_at)
                .values(status="failed", finished_at=finished_at, search_calls_used=search_calls,
                        units_used=units, stats={"error": reason}))

    def quota_used_since(self, since: datetime) -> tuple[int, int]:
        """Search calls and units of every run, of any product, that was busy after `since`."""
        with self._begin() as db:
            row = db.execute(
                select(func.coalesce(func.sum(Run.search_calls_used), 0),
                       func.coalesce(func.sum(Run.units_used), 0))
                .where(func.coalesce(Run.finished_at, Run.started_at) >= since)
            ).one()
        return int(row[0]), int(row[1])

    def load_history(self, product: str, limit: int = 20) -> list[RunInfo]:
        """The product's runs, newest first."""
        with self._begin() as db:
            rows = db.execute(
                select(Run.__table__).join(Product, Product.id == Run.product_id)
                .where(Product.slug == slugify(product))
                .order_by(Run.started_at.desc()).limit(limit)
            ).all()
        return [
            RunInfo(row.started_at, row.finished_at, row.status, row.search_calls_used,
                    row.units_used, int(row.stats.get("counts", {}).get("videos", 0)),
                    int(row.stats.get("counts", {}).get("comments", 0)),
                    str(row.stats.get("error", "")))
            for row in rows
        ]

    def load_progress(self, product: str, videos_from: datetime) -> Progress:
        """The newest good monitoring run, and the saved videos published from then on. A
        one-time look from before `watch` does not count as a run."""
        slug = slugify(product)
        with self._begin() as db:
            last = db.scalar(
                select(func.max(Run.started_at)).join(Product, Product.id == Run.product_id)
                .where(Product.slug == slug, Run.status == "ok", _MONITORING))
            videos = db.execute(
                select(Video.video_id, Video.comment_count, Video.comments_status,
                       Video.transcript_status)
                .join(Product, Product.id == Video.product_id)
                .where(Product.slug == slug, Video.published_at >= videos_from)
            ).all()
        return Progress(last, {
            v.video_id: KnownVideo(v.comment_count or 0, v.comments_status == "error",
                                   v.transcript_status in ("blocked", "error"))
            for v in videos})

    # --- what the scheduled runs have done (daily.py) ------------------------------

    def load_done(self, product: str) -> Done:
        """The newest good monitoring run, whether it was analysed, and the newest report."""
        with self._begin() as db:
            rows = db.execute(
                select(Run.started_at, Run.stats["analysed_at"].as_string(),
                       Run.stats["reported_at"].as_string())
                .join(Product, Product.id == Run.product_id)
                .where(Product.slug == slugify(product), Run.status == "ok", _MONITORING)
                .order_by(Run.started_at.desc())).all()
        if not rows:
            return Done()
        reports = [time for row in rows if (time := parse_time(row[2])) is not None]
        return Done(rows[0][0], rows[0][1] is not None, max(reports, default=None))

    def mark_analysed(self, product: str, run: datetime, at: datetime) -> None:
        """Write on the run that every analysis step finished after it."""
        self._mark(product, run, "analysed_at", at)

    def mark_reported(self, product: str, run: datetime, at: datetime) -> None:
        """Write on the run that a scheduled report was finished from it."""
        self._mark(product, run, "reported_at", at)

    def _mark(self, product: str, run: datetime, key: str, at: datetime) -> None:
        with self._begin() as db:
            db.execute(
                update(Run)
                .where(Run.product_id == self._ensure_product(db, product),
                       Run.started_at == run)
                .values(stats=Run.stats.op("||")(cast({key: _iso(at)}, JSONB))))

    @contextmanager
    def run_lock(self) -> Iterator[bool]:
        """Hold the lock of the scheduled run; False if another one holds it. PostgreSQL
        gives it back by itself when the program is killed, so it can never stay stuck."""
        try:
            connection = self._engine.connect().execution_options(isolation_level="AUTOCOMMIT")
        except OperationalError:
            raise DatabaseUnavailableError(
                f"cannot connect to {safe_url(self._engine.url)}") from None
        try:
            yield bool(connection.scalar(select(func.pg_try_advisory_lock(RUN_LOCK))))
        finally:
            connection.invalidate()  # really closes it, which gives the lock back
            connection.close()

    # --- runs: videos, transcripts, comments ----------------------------------

    def save_run(self, record: Record, fetched: FetchTimes | None = None) -> None:
        """Save a run in the run file's shape, with everything it collected."""
        record = _storable(record)
        summary, videos = record["summary"], list(record["videos"])
        started_at = _required_time(summary["started_at"])
        quota = summary.get("quota") or {}
        keywords = [str(k) for k in summary.get("keywords") or []]
        run: Record = {
            "finished_at": parse_time(summary.get("finished_at")),
            "status": "ok",
            "search_calls_used": int(quota.get("search_calls_used", 0)),
            "units_used": int(quota.get("units_used", 0)),
            "stats": {
                "keywords": keywords,
                "counts": summary.get("counts") or {},
                "stage_seconds": summary.get("stage_seconds") or {},
                "video_ids": [str(v["details"]["video_id"]) for v in videos],  # search order
            },
        }
        with self._begin() as db:
            product_id = self._ensure_product(db, str(summary["product"]))
            db.execute(
                insert(Run)
                .values(product_id=product_id, started_at=started_at, **run)
                .on_conflict_do_update(index_elements=[Run.product_id, Run.started_at], set_=run)
            )
            newest = select(Run.started_at).where(
                Run.product_id == product_id, Run.status == "ok"
            ).order_by(Run.started_at.desc()).limit(1)
            if db.scalar(newest) == started_at:
                # A watched product keeps the keywords it was given by `watch`.
                db.execute(update(Product).where(
                    Product.id == product_id, Product.launch_date.is_(None)).values(
                    keywords=keywords))
            for video in videos:
                self._save_video(db, product_id, video, started_at, fetched or {})

    def _save_video(
        self, db: Connection, product_id: int, record: Record, seen_at: datetime,
        fetched: FetchTimes,
    ) -> None:
        details = record["details"]
        video_id = str(details["video_id"])
        comments, transcript = record["comments"], record["transcript"]
        values: Record = {
            "title": str(details.get("title") or ""),
            "description": str(details.get("description") or ""),
            "channel_title": str(details.get("channel_title") or ""),
            "published_at": parse_time(details.get("published_at")),
            "duration_s": details.get("duration_s"),
            "views": details.get("views"),
            "likes": details.get("likes"),
            "comment_count": details.get("comment_count"),
            "transcript_status": str(transcript["status"]),
            "comments_status": str(comments["status"]),
            "fetched_at": seen_at,
        }
        values["is_sponsored_hint"] = bool(sponsor_hint(values["title"], values["description"]))
        old = db.execute(
            select(Video.id, Video.fetched_at, Video.comments_status).where(
                Video.product_id == product_id, Video.video_id == video_id)
        ).one_or_none()
        if old is None:
            ref = db.execute(
                insert(Video).values(product_id=product_id, video_id=video_id,
                                     data_quality="", **values).returning(Video.id)
            ).scalar_one()
        else:
            ref = old.id
            if seen_at >= old.fetched_at:
                if values["comments_status"] == "error":  # temporary: keep what we have
                    values["comments_status"] = old.comments_status
                db.execute(update(Video).where(Video.id == ref).values(**values))

        self._save_comments(db, ref, comments.get("comments") or [],
                            fetched.get(("comments", video_id), seen_at))
        if transcript["status"] == "ok":
            self._save_transcript(db, ref, transcript["transcript"],
                                  fetched.get(("transcript", video_id), seen_at))
        self._grade(db, ref)

    @staticmethod
    def _save_comments(
        db: Connection, ref: int, comments: Sequence[Record], fetched_at: datetime
    ) -> None:
        rows = {
            str(c["comment_id"]): {
                "video_ref": ref,
                "comment_id": str(c["comment_id"]),
                "text": str(c.get("text") or ""),
                "like_count": int(c.get("like_count") or 0),
                "published_at": parse_time(c.get("published_at")),
                "language": detect_language(clean_text(str(c.get("text") or ""))),
                "fetched_at": fetched_at,
            }
            for c in comments
        }
        if not rows:
            return
        new = insert(Comment)
        changed = ("text", "like_count", "published_at", "language", "fetched_at")
        db.execute(
            new.on_conflict_do_update(
                index_elements=[Comment.video_ref, Comment.comment_id],
                set_={name: new.excluded[name] for name in changed},
                where=new.excluded.fetched_at >= Comment.fetched_at,
            ),
            list(rows.values()),
        )

    @staticmethod
    def _save_transcript(
        db: Connection, ref: int, transcript: Record, fetched_at: datetime
    ) -> None:
        values = {
            "language": str(transcript["language"]),
            "caption_type": str(transcript["caption_type"]),
            "text": str(transcript["text"]),
            "fetched_at": fetched_at,
        }
        new = insert(Transcript).values(video_ref=ref, **values)
        db.execute(
            new.on_conflict_do_update(
                index_elements=[Transcript.video_ref],
                set_=values,
                where=new.excluded.fetched_at >= Transcript.fetched_at,
            )
        )

    @staticmethod
    def _grade(db: Connection, ref: int) -> None:
        """Make the video's status columns agree with what is really saved for it."""
        language = db.scalar(select(Transcript.language).where(Transcript.video_ref == ref))
        video = db.execute(
            select(Video.transcript_status, Video.comments_status).where(Video.id == ref)
        ).one()
        db.execute(update(Video).where(Video.id == ref).values(
            language=language,
            transcript_status="ok" if language is not None else video.transcript_status,
            data_quality=_quality(video.comments_status, language is not None),
        ))

    def load_run(self, product: str) -> Record | None:
        """The product's newest run in the run file's shape, videos in search order, or None.
        Videos that were purged since are left out.

        A monitoring run only holds what was new that day, so the other videos of the launch
        follow it: work an earlier day could not finish is then still found."""
        with self._begin() as db:
            run = db.execute(
                select(Run.started_at, Run.finished_at, Run.stats, Run.search_calls_used,
                       Run.units_used, Run.product_id, Product.name, Product.window_start,
                       Product.window_end, _MONITORING.label("monitoring"))
                .join(Product, Product.id == Run.product_id)
                .where(Product.slug == slugify(product), Run.status == "ok")
                .order_by(Run.started_at.desc()).limit(1)
            ).one_or_none()
            if run is None:
                return None
            order = [str(v) for v in run.stats.get("video_ids", [])]
            if run.monitoring and run.window_start is not None:
                window = Window(run.window_start, run.window_end)
                order += db.scalars(
                    select(Video.video_id)
                    .where(Video.product_id == run.product_id, Video.video_id.not_in(order),
                           Video.published_at >= window.videos_from())
                    .order_by(Video.published_at.desc(), Video.video_id)).all()
            videos = db.execute(select(Video.__table__).where(
                Video.product_id == run.product_id, Video.video_id.in_(order))).all()
            refs = [v.id for v in videos]
            transcripts = {t.video_ref: t for t in db.execute(
                select(Transcript.__table__).where(Transcript.video_ref.in_(refs)))}
            comments: dict[int, list[Record]] = {ref: [] for ref in refs}
            ids = {v.id: v.video_id for v in videos}
            for c in db.execute(select(Comment.__table__).where(Comment.video_ref.in_(refs))
                                .order_by(Comment.id)):
                comments[c.video_ref].append({
                    "comment_id": c.comment_id, "video_id": ids[c.video_ref], "text": c.text,
                    "like_count": c.like_count, "published_at": _youtube_time(c.published_at)})
        by_id = {v.video_id: v for v in videos}
        return {
            "summary": {
                "product": run.name,
                "keywords": run.stats.get("keywords", []),
                "started_at": _iso(run.started_at),
                "finished_at": _iso(run.finished_at) if run.finished_at else "",
                "stage_seconds": run.stats.get("stage_seconds", {}),
                "counts": run.stats.get("counts", {}),
                "quota": {"search_calls_used": run.search_calls_used,
                          "units_used": run.units_used},
            },
            "videos": [
                self._video_record(by_id[v], transcripts.get(by_id[v].id), comments[by_id[v].id])
                for v in order if v in by_id
            ],
        }

    @staticmethod
    def _video_record(video: Any, transcript: Any, comments: list[Record]) -> Record:
        vid = video.video_id
        return {
            "details": {
                "video_id": vid, "title": video.title, "description": video.description,
                "channel_title": video.channel_title,
                "published_at": _youtube_time(video.published_at),
                "duration_s": video.duration_s, "views": video.views, "likes": video.likes,
                "comment_count": video.comment_count,
            },
            "comments": {"video_id": vid, "status": video.comments_status, "comments": comments},
            "transcript": {
                "video_id": vid,
                "status": video.transcript_status,
                "transcript": None if transcript is None else {
                    "video_id": vid, "language": transcript.language,
                    "caption_type": transcript.caption_type, "text": transcript.text},
            },
            "data_quality": video.data_quality,
        }

    # --- extractions ----------------------------------------------------------

    def save_video_extraction(self, record: Record) -> None:
        """Save one video's analysis, in the extraction file's shape."""
        record = _storable(record)
        video_id, combined = str(record["video_id"]), record["combined"]
        pieces = list(record.get("pieces") or [])
        with self._begin() as db:
            product_id = self._ensure_product(db, str(record["product"]))
            published_at, group = self._video_facts(db, product_id, video_id)
            self._upsert_extractions(db, [{
                "product_id": product_id, "source_type": "video", "source_id": video_id,
                "video_id": video_id, "status": str(record["status"]),
                # "" when no piece could be analysed, so there is no verdict
                "overall_sentiment": str(combined["overall_sentiment"] or ""),
                "aspects": list(combined["aspects"]), "claims": list(combined["claims"]),
                "red_flags": list(combined["red_flags"]),
                "model": ", ".join(sorted({str(p["model"]) for p in pieces if p["model"]})),
                "prompt_version": str(record["prompt_version"]),
                "language": str(record.get("language") or "") or None,
                "published_at": published_at, "sponsor_group": group,
                "details": {"caption_type": str(record.get("caption_type") or ""),
                            "pieces": pieces},
                "created_at": _required_time(record["created_at"]),
            }])

    def save_comment_labels(self, record: Record) -> int:
        """Save one video's comment labels, in the comments file's shape. Comments that
        failed are not stored, so the next run tries them again. Returns how many were."""
        record = _storable(record)
        video_id, created_at = str(record["video_id"]), _required_time(record["created_at"])
        rows = {str(r["comment_id"]): r for r in record["comments"] if r["status"] == "ok"}
        with self._begin() as db:
            product_id = self._ensure_product(db, str(record["product"]))
            _, group = self._video_facts(db, product_id, video_id)
            self._upsert_extractions(db, [{
                "product_id": product_id, "source_type": "comment", "source_id": comment_id,
                "video_id": video_id, "status": "ok",
                "overall_sentiment": str(row["sentiment"]),
                "aspects": list(row["aspects"]), "claims": [],
                "red_flags": [{"type": row["red_flag"]}] if row.get("red_flag") else [],
                "model": str(row["model"]), "prompt_version": str(record["prompt_version"]),
                "language": str(row.get("language") or "") or None,
                "published_at": parse_time(row.get("published_at")), "sponsor_group": group,
                # Likes as they were when labelled: a like more must not rewrite a report card.
                "details": {"like_count": int(row.get("like_count") or 0),
                            "copies": int(row.get("copies") or 0)},
                "created_at": created_at,
            } for comment_id, row in rows.items()])
        return len(rows)

    @staticmethod
    def _video_facts(
        db: Connection, product_id: int, video_id: str
    ) -> tuple[datetime | None, str]:
        """Publish time and sponsorship group; unknown when the video is not saved."""
        row = db.execute(select(Video.published_at, Video.is_sponsored_hint).where(
            Video.product_id == product_id, Video.video_id == video_id)).one_or_none()
        if row is None:
            return None, "unknown"
        return row.published_at, "sponsored" if row.is_sponsored_hint else "organic"

    @staticmethod
    def _upsert_extractions(db: Connection, rows: list[Record]) -> None:
        if not rows:
            return
        key = ("product_id", "source_type", "source_id", "prompt_version")
        new = insert(Extraction)
        db.execute(
            new.on_conflict_do_update(
                index_elements=list(key),
                set_={name: new.excluded[name] for name in rows[0] if name not in key},
                where=new.excluded.created_at >= Extraction.created_at,
            ),
            rows,
        )

    def load_extractions(self, product: str) -> list[Record]:
        """Every analysed video and labelled comment, in the shape of the extraction files:
        one record per video, and one per video with comments. Only the newest analysis of
        each item counts, so an old prompt version is never added on top.

        Two fields replace the file's `run_file`: `published_at` and `sponsor_group`. A
        comment's `text` is "" when the comment itself was already purged."""
        age = func.row_number().over(
            partition_by=(Extraction.source_type, Extraction.source_id),
            order_by=(Extraction.created_at.desc(), Extraction.id.desc()),
        )
        ranked = (
            select(Extraction.id, age.label("age"))
            .join(Product, Product.id == Extraction.product_id)
            .where(Product.slug == slugify(product))
            .subquery()
        )
        with self._begin() as db:
            rows = db.execute(
                select(Extraction.__table__, Comment.text.label("text"))
                .outerjoin(Video, and_(Video.product_id == Extraction.product_id,
                                       Video.video_id == Extraction.video_id))
                .outerjoin(Comment, and_(Comment.video_ref == Video.id,
                                         Comment.comment_id == Extraction.source_id,
                                         Extraction.source_type == "comment"))
                .where(Extraction.id.in_(select(ranked.c.id).where(ranked.c.age == 1)))
                .order_by(Extraction.video_id, Extraction.id)
            ).all()
        videos: list[Record] = []
        comments: dict[str, Record] = {}
        for row in rows:
            if row.source_type == "video":
                videos.append(self._extraction_record(product, row))
                continue
            record = comments.setdefault(row.video_id, {
                "source_type": "comments", "video_id": row.video_id, "product": product,
                "sponsor_group": row.sponsor_group, "comments": []})
            record["comments"].append({
                "comment_id": row.source_id, "text": clean_text(row.text or ""),
                "language": row.language or "", "like_count": row.details.get("like_count", 0),
                "published_at": _youtube_time(row.published_at),
                "copies": row.details.get("copies", 0), "status": row.status,
                "sentiment": row.overall_sentiment, "aspects": row.aspects,
                "red_flag": row.red_flags[0]["type"] if row.red_flags else None,
                "model": row.model, "error": "", "prompt_version": row.prompt_version})
        return [*videos, *comments.values()]

    @staticmethod
    def _extraction_record(product: str, row: Any) -> Record:
        return {
            "source_type": "video", "video_id": row.video_id, "product": product,
            "language": row.language or "", "caption_type": row.details.get("caption_type", ""),
            "prompt_version": row.prompt_version, "created_at": _iso(row.created_at),
            "status": row.status, "published_at": _youtube_time(row.published_at),
            "sponsor_group": row.sponsor_group,
            "combined": {"overall_sentiment": row.overall_sentiment or None, "aspects": row.aspects,
                         "claims": row.claims, "red_flags": row.red_flags},
            "pieces": row.details.get("pieces", []),
        }

    # --- topics ---------------------------------------------------------------

    def save_topic_map(self, record: Record) -> None:
        """Replace the product's topic mapping, as `topics.TopicMap.to_record()` gives it."""
        record = _storable(record)
        groups = [(str(t["name"]), t["members"]) for t in record["topics"]]
        groups.append(("other", record.get("other") or []))
        created_at = _required_time(record["created_at"])
        updated_at = _required_time(record.get("updated_at", record["created_at"]))
        with self._begin() as db:
            product_id = self._ensure_product(db, str(record["product"]))
            db.execute(delete(TopicMapRow).where(TopicMapRow.product_id == product_id))
            rows = [
                {"product_id": product_id, "member": str(member), "aspect": aspect,
                 "model": str(record.get("model", "")),
                 "prompt_version": str(record.get("prompt_version", "")),
                 "created_at": created_at, "updated_at": updated_at}
                for aspect, members in groups for member in members
            ]
            if rows:
                db.execute(insert(TopicMapRow), rows)

    def load_topic_map(self, product: str) -> Record | None:
        """The mapping as a `topics.TopicMap` record, topics in their saved order, or None."""
        with self._begin() as db:
            rows = db.execute(
                select(TopicMapRow.__table__, Product.name)
                .join(Product, Product.id == TopicMapRow.product_id)
                .where(Product.slug == slugify(product)).order_by(TopicMapRow.id)
            ).all()
        if not rows:
            return None
        topics: dict[str, list[str]] = {}
        for row in rows:
            topics.setdefault(row.aspect, []).append(row.member)
        other = topics.pop("other", [])
        return {
            "product": rows[0].name, "model": rows[0].model,
            "prompt_version": rows[0].prompt_version, "created_at": _iso(rows[0].created_at),
            "updated_at": _iso(rows[0].updated_at),
            "topics": [{"name": name, "members": members} for name, members in topics.items()],
            "other": other,
        }

    # --- totals ----------------------------------------------------------------

    def save_scores(
        self, product: str, aspect_rows: Iterable[Record], overall_rows: Iterable[Record]
    ) -> None:
        """Replace the product's opinion counts (FR-16), given as `totals.count_rows()` rows.
        An overall row has no aspect."""
        with self._begin() as db:
            product_id = self._ensure_product(db, product)
            db.execute(delete(AspectScore).where(AspectScore.product_id == product_id))
            rows = [
                {"product_id": product_id, "aspect": row.get("aspect"),
                 "day": date.fromisoformat(row["date"]) if row["date"] else None,
                 "sponsor_group": row["group"],
                 **{name: row[name] for name in (
                     "language", "source", "positive", "neutral", "negative")}}
                for row in (*aspect_rows, *overall_rows)
            ]
            if rows:
                db.execute(insert(AspectScore), rows)

    # --- report cards ----------------------------------------------------------

    def save_cards(self, product: str, cards: Iterable[Record]) -> None:
        """Replace the product's report cards, given in the shape of `report.Card`."""
        rows: list[Record] = [_storable(card) for card in cards]
        with self._begin() as db:
            product_id = self._ensure_product(db, product)
            db.execute(delete(TopicCard).where(TopicCard.product_id == product_id))
            if rows:
                db.execute(insert(TopicCard), [
                    {"product_id": product_id, "aspect": card["topic"],
                     "notes": card.get("notes") or [],
                     "created_at": _required_time(card["created_at"]),
                     **{name: card[name] for name in (
                         "summary", "dislikes", "likes", "requests", "comments_sent",
                         "comments_total", "reviewer_quotes_sent", "model", "prompt_version",
                         "fingerprint")}}
                    for card in rows
                ])

    def load_cards(self, product: str) -> list[Record]:
        with self._begin() as db:
            rows = db.execute(
                select(TopicCard.__table__).join(Product, Product.id == TopicCard.product_id)
                .where(Product.slug == slugify(product)).order_by(TopicCard.id)
            ).mappings().all()
        hidden = ("id", "product_id", "aspect", "created_at")
        return [
            {"topic": row["aspect"], "created_at": _iso(row["created_at"]),
             **{name: value for name, value in row.items() if name not in hidden}}
            for row in rows
        ]

    def oldest_youtube_data(self) -> datetime | None:
        """When the oldest data that `purge()` would delete was fetched or written."""
        columns = (Comment.fetched_at, Transcript.fetched_at, Video.fetched_at,
                   Extraction.created_at, TopicCard.created_at)
        with self._begin() as db:
            times = [db.scalar(select(func.min(column))) for column in columns]
            times.append(db.scalar(select(func.min(Run.started_at)).where(
                Run.stats.has_key("video_ids"))))
        return min((time for time in times if time is not None), default=None)

    # --- the 30-day deletion (NFR-07) -------------------------------------------

    def purge(self, now: datetime, days: int = RETENTION_DAYS) -> dict[str, int]:
        """Delete YouTube data fetched, and quotes written, more than `days` ago. Returns how
        many rows went, per table. Counts, topic names and run statistics stay."""
        if days < 0:
            raise ValueError("days cannot be negative")
        cutoff = now - timedelta(days=days)
        deleted: dict[str, int] = {}
        with self._begin() as db:
            for name, statement in (
                ("comments", delete(Comment).where(Comment.fetched_at < cutoff)),
                ("transcripts", delete(Transcript).where(Transcript.fetched_at < cutoff)),
                ("videos", delete(Video).where(Video.fetched_at < cutoff)),
                ("extractions", delete(Extraction).where(Extraction.created_at < cutoff)),
                ("topic_cards", delete(TopicCard).where(TopicCard.created_at < cutoff)),
            ):
                deleted[name] = db.execute(statement).rowcount
            db.execute(update(Run).where(Run.started_at < cutoff).values(
                stats=Run.stats.op("-")("video_ids")))
        return deleted


# --- opening it ----------------------------------------------------------------


class NoDatabaseError(DatabaseError):
    """DATABASE_URL is missing or not an address: a usage error, not a failed run."""


@contextmanager
def open_store(settings: Settings) -> Iterator[Store]:
    """The database, checked before any quota or LLM call is spent."""
    if not settings.database_url:
        raise NoDatabaseError("DATABASE_URL is not set. Add it to .env (see .env.example)")
    try:
        engine = connect(settings.database_url)
    except DatabaseError as exc:
        raise NoDatabaseError(str(exc)) from None
    try:
        require_up_to_date(engine)
        yield Store(engine)
    finally:
        engine.dispose()


OpenStore = Callable[[Settings], AbstractContextManager[Store]]
