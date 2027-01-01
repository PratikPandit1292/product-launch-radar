"""The database tables (ADR-0003, docs/03-design/data-model.md), as typed classes.

Changing a table here is not enough: write a new numbered migration in `migrations/versions/`
too (a test compares both). The "only once" rules are unique constraints, so running the same
step twice can never count anything twice.

Raw YouTube data (videos, transcripts, comments) carries `fetched_at`, for the 30-day deletion
(NFR-07). Extractions and topic cards hold quotes, so they are deleted by `created_at`. No
table stores a commenter's name or ID (D5).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    MetaData,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Fixed names for every rule, so a later migration can find and change it.
NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING)
    type_annotation_map = {
        str: Text(),
        datetime: DateTime(timezone=True),
        dict[str, Any]: JSONB(),
        list[Any]: JSONB(),
    }


class Product(Base):
    """What we watch, and its 28-day window (ADR-0005)."""

    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'completed')", name="status"),
        CheckConstraint("window_end >= window_start", name="window"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    # `slugify(name)`, as in today's folder names: "iPhone 17" and "iphone 17" are one product.
    slug: Mapped[str] = mapped_column(unique=True)
    name: Mapped[str]
    keywords: Mapped[list[Any]]
    launch_date: Mapped[date | None]
    window_start: Mapped[date | None]
    window_end: Mapped[date | None]
    status: Mapped[str] = mapped_column(server_default="active")
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Run(Base):
    __tablename__ = "runs"
    __table_args__ = (
        UniqueConstraint("product_id", "started_at"),
        CheckConstraint("status IN ('running', 'ok', 'failed')", name="status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="CASCADE"), index=True
    )
    started_at: Mapped[datetime]
    finished_at: Mapped[datetime | None]
    status: Mapped[str] = mapped_column(server_default="running")
    search_calls_used: Mapped[int] = mapped_column(server_default="0")
    units_used: Mapped[int] = mapped_column(server_default="0")
    stats: Mapped[dict[str, Any]]


class Video(Base):
    __tablename__ = "videos"
    __table_args__ = (UniqueConstraint("product_id", "video_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    video_id: Mapped[str]  # YouTube's ID
    title: Mapped[str]
    description: Mapped[str]
    channel_title: Mapped[str]
    published_at: Mapped[datetime | None]
    duration_s: Mapped[int | None]
    views: Mapped[int | None] = mapped_column(BigInteger)
    likes: Mapped[int | None] = mapped_column(BigInteger)
    comment_count: Mapped[int | None] = mapped_column(BigInteger)
    is_sponsored_hint: Mapped[bool] = mapped_column(server_default="false")
    transcript_status: Mapped[str]
    comments_status: Mapped[str]
    data_quality: Mapped[str]
    language: Mapped[str | None]
    fetched_at: Mapped[datetime] = mapped_column(index=True)


class Transcript(Base):
    __tablename__ = "transcripts"

    id: Mapped[int] = mapped_column(primary_key=True)
    video_ref: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), unique=True
    )
    language: Mapped[str]
    caption_type: Mapped[str]
    text: Mapped[str]
    fetched_at: Mapped[datetime] = mapped_column(index=True)


class Comment(Base):
    """A comment's text and likes. Never its author (D5)."""

    __tablename__ = "comments"
    __table_args__ = (UniqueConstraint("video_ref", "comment_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    video_ref: Mapped[int] = mapped_column(ForeignKey("videos.id", ondelete="CASCADE"))
    comment_id: Mapped[str]  # YouTube's ID
    text: Mapped[str]
    like_count: Mapped[int] = mapped_column(server_default="0")
    published_at: Mapped[datetime | None]
    language: Mapped[str | None]
    fetched_at: Mapped[datetime] = mapped_column(index=True)


class Extraction(Base):
    """What the LLM said about one video or one comment, once per prompt version.

    Date, language and sponsorship are copied here, so totals still work after the video and
    its comments are deleted."""

    __tablename__ = "extractions"
    __table_args__ = (
        UniqueConstraint("product_id", "source_type", "source_id", "prompt_version"),
        CheckConstraint("source_type IN ('video', 'comment')", name="source_type"),
        CheckConstraint("status IN ('ok', 'partial', 'failed')", name="status"),
        CheckConstraint(
            "sponsor_group IN ('sponsored', 'organic', 'unknown')", name="sponsor_group"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    source_type: Mapped[str]
    source_id: Mapped[str]  # the YouTube video or comment ID
    video_id: Mapped[str]  # the YouTube video, also for a comment
    status: Mapped[str] = mapped_column(server_default="ok")
    overall_sentiment: Mapped[str]
    aspects: Mapped[list[Any]]
    claims: Mapped[list[Any]]
    red_flags: Mapped[list[Any]]
    language: Mapped[str | None]
    published_at: Mapped[datetime | None]  # of the video or the comment
    sponsor_group: Mapped[str] = mapped_column(server_default="unknown")
    details: Mapped[dict[str, Any]] = mapped_column(server_default="{}")  # pieces, or likes
    model: Mapped[str]
    prompt_version: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(index=True)


class TopicMapRow(Base):
    """One free-form topic name and the standard topic it belongs to (ADR-0006)."""

    __tablename__ = "topic_map"
    __table_args__ = (UniqueConstraint("product_id", "member"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    member: Mapped[str]
    aspect: Mapped[str]
    model: Mapped[str]
    prompt_version: Mapped[str]
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]


class AspectScore(Base):
    """Opinion counts (FR-16). `aspect` empty: the overall feeling, not one topic.
    `day` empty: the publish day is not known. Empty values count as equal in the unique
    rule, so these rows cannot be stored twice either."""

    __tablename__ = "aspect_scores"
    __table_args__ = (
        UniqueConstraint(
            "product_id", "day", "aspect", "language", "source", "sponsor_group",
            name="uq_aspect_scores_leaf",
            postgresql_nulls_not_distinct=True,
        ),
        CheckConstraint("source IN ('video', 'comment')", name="source"),
        CheckConstraint(
            "sponsor_group IN ('sponsored', 'organic', 'unknown')", name="sponsor_group"
        ),
        CheckConstraint("positive >= 0 AND neutral >= 0 AND negative >= 0", name="counts"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    day: Mapped[date | None]
    aspect: Mapped[str | None]
    language: Mapped[str]
    source: Mapped[str]
    sponsor_group: Mapped[str]
    positive: Mapped[int]
    neutral: Mapped[int]
    negative: Mapped[int]


class TopicCard(Base):
    """The report's current card for one topic (FR-23)."""

    __tablename__ = "topic_cards"
    __table_args__ = (UniqueConstraint("product_id", "aspect"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    aspect: Mapped[str]
    summary: Mapped[str]
    dislikes: Mapped[list[Any]]
    likes: Mapped[list[Any]]
    requests: Mapped[list[Any]]
    notes: Mapped[list[Any]]
    comments_sent: Mapped[int]
    comments_total: Mapped[int]
    reviewer_quotes_sent: Mapped[int]
    model: Mapped[str]
    prompt_version: Mapped[str]
    fingerprint: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(index=True)
