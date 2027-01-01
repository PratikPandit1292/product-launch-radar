"""M3: count how people feel about each topic (FR-16), the Aggregator in the design.

Reads what earlier steps saved for one product and counts opinions per standard topic,
split by source (reviewers in videos, audience in comments), language, sponsored versus
organic, and the day the video or comment was published. No LLM call: the same files
always give the same totals, at no cost.

Counting rules:
- An **opinion** is one (item, topic, sentiment). A comment naming "mileage" and "fuel
  efficiency" (both the topic mileage) is one opinion; a reviewer praising "camera
  daylight" and criticising "camera low light" gives camera one positive and one negative
  opinion, because those are two real opinions.
- Videos and comments are counted apart, so a few reviews are not lost among thousands of
  comments. A comment counts as sponsored when the video it is under looks sponsored
  (FR-11 hint).
- Free-form names come from the extractions; `topics.TopicMap` gives their standard
  topic. Names it does not know yet are counted as `unmapped`, never dropped.

Saved in the database (`aspect_scores`): counts, topic names and dates only, never YouTube
text. The product's rows are replaced every time (idempotent). Extractions are purged after 30
days, so totals cover what is saved now, which the 28-day window fits inside.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal, Protocol

from launch_radar.topics import TopicMap, TopicReader, load_topic_map, norm

UNMAPPED = "unmapped"  # a name the topic mapping does not know yet
FEW = 20  # fewer opinions than this: shown as "few", too little to trust a percentage
SENTIMENTS = ("positive", "neutral", "negative")
HINDI = ("hi", "hinglish")  # reported together as Hindi, as in the accuracy test

Source = Literal["video", "comment"]
Group = Literal["sponsored", "organic", "unknown"]


# --- reading what was saved ----------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """One analysed video (the reviewer's view) or one labelled comment."""

    source: Source
    item_id: str  # video_id or comment_id
    video_id: str
    sentiment: str  # the overall feeling of the video or comment
    language: str  # en / hi / hinglish
    day: str | None  # YYYY-MM-DD it was published; None when it is not known
    group: Group
    red_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Mention:
    """One opinion: an item's feeling about one standard topic."""

    item: Item
    topic: str  # a standard topic, "other" or "unmapped"
    sentiment: str


@dataclass(frozen=True)
class Loaded:
    items: list[Item]
    mentions: list[Mention]
    unmapped: Counter[str]  # free-form names the topic mapping does not know yet


def to_day(value: Any) -> str | None:
    """'2026-10-14T08:00:00Z' -> '2026-10-14'; None if it is not a timestamp."""
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        return None


Opinions = list[tuple[str, str]]  # (free-form name, sentiment)


def _opinions(aspects: Any) -> Opinions:
    return [(str(a["name"]), str(a["sentiment"])) for a in aspects or []]


def _group(record: Mapping[str, Any]) -> Group:
    value = record["sponsor_group"]
    return value if value in ("sponsored", "organic") else "unknown"


def _video_items(record: dict[str, Any]) -> list[tuple[Item, Opinions]]:
    if record["status"] not in ("ok", "partial"):
        return []
    video_id, combined = str(record["video_id"]), record["combined"]
    flags = tuple(str(flag["type"]) for flag in combined["red_flags"])
    item = Item("video", video_id, video_id, str(combined["overall_sentiment"]),
                str(record["language"]), to_day(record["published_at"]), _group(record), flags)
    return [(item, _opinions(combined["aspects"]))]


def _comment_items(record: dict[str, Any]) -> list[tuple[Item, Opinions]]:
    found: list[tuple[Item, Opinions]] = []
    for row in record["comments"]:
        if row["status"] != "ok":
            continue
        flags = (str(row["red_flag"]),) if row["red_flag"] else ()
        item = Item("comment", str(row["comment_id"]), str(record["video_id"]),
                    str(row["sentiment"]), str(row["language"]), to_day(row["published_at"]),
                    _group(record), flags)
        found.append((item, _opinions(row["aspects"])))
    return found


def load_mentions(
    extractions: Iterable[dict[str, Any]], topic_map: TopicMap | None
) -> Loaded:
    """Every analysed video and labelled comment (`Store.load_extractions`), and their
    opinions per standard topic. Failed ones are left out."""
    items: list[Item] = []
    mentions: list[Mention] = []
    unmapped: Counter[str] = Counter()
    for record in extractions:
        reader = _comment_items if record["source_type"] == "comments" else _video_items
        for item, opinions in reader(record):
            items.append(item)
            seen: set[tuple[str, str]] = set()
            for raw_name, sentiment in opinions:
                name = norm(raw_name)
                topic = topic_map.lookup(name) if topic_map is not None else None
                if topic is None:
                    topic = UNMAPPED
                    unmapped[name] += 1
                opinion = (topic, sentiment)
                if opinion not in seen:  # same topic and feeling twice: one opinion
                    seen.add(opinion)
                    mentions.append(Mention(item, *opinion))
    return Loaded(items, mentions, unmapped)


# --- counting ------------------------------------------------------------------------


@dataclass(frozen=True)
class Split:
    """How many positive, neutral and negative opinions."""

    positive: int = 0
    neutral: int = 0
    negative: int = 0

    @property
    def total(self) -> int:
        return self.positive + self.neutral + self.negative

    def share(self, sentiment: str) -> float:
        """The share (0 to 1) of one sentiment; 0 when there is nothing."""
        return 0.0 if self.total == 0 else int(getattr(self, sentiment)) / self.total

    @property
    def few(self) -> bool:
        return self.total < FEW


ScoreKey = tuple[str | None, str, str, str, str]  # day, aspect, language, source, group


def count_rows(
    pairs: Iterable[tuple[Item, str, str]], *, with_aspect: bool
) -> list[dict[str, Any]]:
    """Leaf rows like the data model's AspectScore: one per (day, aspect, language,
    source, group), with positive, neutral and negative counts. Totals over "all" are
    added up when read (`split()`), so nothing is counted twice."""
    counts: dict[ScoreKey, Counter[str]] = {}
    for item, aspect, sentiment in pairs:
        key = (item.day, aspect, item.language, item.source, item.group)
        counts.setdefault(key, Counter())[sentiment] += 1
    rows = []
    for (day, aspect, language, source, group), c in sorted(
        counts.items(), key=lambda kv: tuple("" if v is None else v for v in kv[0])
    ):
        row: dict[str, Any] = {"date": day}
        if with_aspect:
            row["aspect"] = aspect
        row |= {"language": language, "source": source, "group": group}
        row |= {s: c[s] for s in SENTIMENTS}
        rows.append(row)
    return rows


def _matches(row: Mapping[str, Any], where: Mapping[str, Any]) -> bool:
    for key, wanted in where.items():
        value = row.get(key)
        if key == "language" and wanted == "hindi":
            if value not in HINDI:
                return False
        elif callable(wanted):
            if not wanted(value):
                return False
        elif value != wanted:
            return False
    return True


def split(rows: Iterable[Mapping[str, Any]], **where: Any) -> Split:
    """Add up the rows that match: e.g. `split(rows, aspect="mileage", source="comment",
    language="hindi")`. A callable matches when it returns True for the value."""
    totals = Counter[str]()
    for row in rows:
        if _matches(row, where):
            for s in SENTIMENTS:
                totals[s] += int(row[s])
    return Split(totals["positive"], totals["neutral"], totals["negative"])


def iso_week(day: str | None) -> str | None:
    if day is None:
        return None
    year, week, _ = date.fromisoformat(day).isocalendar()
    return f"{year}-W{week:02d}"


# --- one run -------------------------------------------------------------------------


class NothingToCountError(ValueError):
    """The product has no analysed videos or labelled comments yet."""


@dataclass(frozen=True)
class Totals:
    product: str
    record: dict[str, Any]
    notes: list[str] = field(default_factory=list)

    @property
    def aspect_rows(self) -> list[dict[str, Any]]:
        return list(self.record["aspect_scores"])

    @property
    def overall_rows(self) -> list[dict[str, Any]]:
        return list(self.record["overall_scores"])

    def topics(self) -> list[str]:
        """Standard topics by number of opinions; "other" and "unmapped" last."""
        names = {row["aspect"] for row in self.aspect_rows}
        last = {"other": 1, UNMAPPED: 2}

        def order(name: str) -> tuple[int, int, str]:
            return (last.get(name, 0), -split(self.aspect_rows, aspect=name).total, name)
        return sorted(names, key=order)


class TotalsStore(TopicReader, Protocol):
    """The part of `db.store.Store` that counting uses."""

    def load_extractions(self, product: str) -> list[dict[str, Any]]: ...

    def save_scores(
        self, product: str, aspect_rows: Iterable[dict[str, Any]],
        overall_rows: Iterable[dict[str, Any]],
    ) -> None: ...


def build_totals(
    product: str,
    store: TotalsStore,
    *,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Totals:
    """Count the product's opinions and save them. Raises `NothingToCountError`."""
    topic_map = load_topic_map(store, product)
    loaded = load_mentions(store.load_extractions(product), topic_map)
    if not loaded.items:
        raise NothingToCountError(f"nothing analysed or labelled for {product!r} yet")

    notes: list[str] = []
    if topic_map is None:
        notes.append(f'no topics yet: run launch-radar topics "{product}" first')
    elif loaded.unmapped:
        notes.append(
            f"{len(loaded.unmapped)} topic names have no standard topic yet: run "
            f'launch-radar topics "{product}" to place them'
        )

    videos = {i.video_id for i in loaded.items if i.source == "video"}
    commented = {i.video_id for i in loaded.items if i.source == "comment"}
    sponsored = {i.video_id for i in loaded.items if i.group == "sponsored"}
    flags = Counter((i.source, flag) for i in loaded.items for flag in i.red_flags)
    record: dict[str, Any] = {
        "product": product,
        "created_at": clock().isoformat(),
        "topics_updated_at": topic_map.updated_at if topic_map is not None else None,
        "based_on": {
            "videos": len(videos),
            "comments": sum(i.source == "comment" for i in loaded.items),
            "videos_with_comments": len(commented),
            "sponsored_videos": len(sponsored),
            "no_date": sum(i.day is None for i in loaded.items),
        },
        "aspect_scores": count_rows(
            ((m.item, m.topic, m.sentiment) for m in loaded.mentions), with_aspect=True
        ),
        "overall_scores": count_rows(
            ((i, "", i.sentiment) for i in loaded.items), with_aspect=False
        ),
        "red_flags": [
            {"source": source, "type": flag, "count": n}
            for (source, flag), n in sorted(flags.items())
        ],
        "unmapped": dict(loaded.unmapped.most_common()),
    }
    store.save_scores(product, record["aspect_scores"], record["overall_scores"])
    return Totals(product, record, notes)
