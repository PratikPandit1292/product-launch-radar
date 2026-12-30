"""M3: topic cards and the first report (FR-22, FR-23).

For every standard topic, a card says what the numbers are, why people feel that way and
what they ask for, with links to the comments and videos that say it. The rule is: the
LLM writes words, code writes numbers and quotes.

- Numbers come from `totals` (FR-16), never from the LLM.
- `load_evidence()` gathers, per topic, the comments that mention it and the reviewers'
  evidence quotes about it. `select_comments()` picks up to 120 comments, balanced by
  sentiment (each sentiment gets a fair share, so complaints and requests are not lost)
  and most-liked first; a character budget keeps the request small enough for the free
  backup provider.
- The LLM (prompt s1) gets the numbered sources (C1, C2, ... comments; R1, ... reviewer
  quotes) and returns a short summary plus dislikes, likes and requests, each point
  listing the sources that say it. `check_points()` drops cited IDs that do not exist and
  points left with none. "N comments" under a point is counted by code from its citations,
  and the quotes shown are copied from the files, so a quote can never be made up.
- Each card is saved with a fingerprint of the exact sources sent: an unchanged topic is
  never sent again. One failed card is reported as "not available" and never stops the
  report (NFR-04).

The report is Markdown in `data/reports/<product>/<date>.md`. It holds YouTube text
(quotes), so it stays in the git-ignored `data/` folder and is purged after 30 days like
the other files (NFR-07).
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from launch_radar import prompts
from launch_radar.cache import RETENTION_DAYS
from launch_radar.collector import slugify
from launch_radar.config import Settings
from launch_radar.extract import (
    COMMENT_BACKUP,
    DEFAULT_EXTRACTIONS_DIR,
    MAIN,
    ProviderChoice,
    available_providers,
    make_client,
    write_json,
)
from launch_radar.extraction import ExtractionFormatError, parse_json_form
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
from launch_radar.topics import (
    COMMENTS_SUFFIX,
    DEFAULT_TOPICS_DIR,
    OTHER,
    TopicMap,
    load_topic_map,
    norm,
)
from launch_radar.totals import (
    DEFAULT_TOTALS_DIR,
    FEW,
    UNMAPPED,
    Split,
    Totals,
    build_totals,
    split,
)

logger = logging.getLogger(__name__)

DEFAULT_REPORTS_DIR = Path("data/reports")
CARDS_FILE = "cards.json"
CARDS_SCHEMA_VERSION = 1
MAX_COMMENTS = 120  # comments sent per topic
MIN_PER_SENTIMENT = 20  # each sentiment's share of the sample, when it has that many
MAX_REVIEWER_QUOTES = 20
MAX_PROMPT_CHARS = 16_000  # keeps one card well under the free backup's 8,000 tokens/min
MAX_POINTS = 4  # per list (dislikes, likes)
MAX_REQUESTS = 3
QUOTES_PER_POINT = 2
QUOTE_CHARS = 200
RED_FLAGS_SHOWN = 10
# The LLM only writes; a few hundred short comments need no deep thinking.
REPORT_PROVIDERS: tuple[ProviderChoice, ...] = (MAIN, COMMENT_BACKUP)
# From docs/04-testing/evaluation.md (fresh check, 2026-12-29, comment prompt c1).
ACCURACY_NOTE = (
    "Sentiment labels are written by AI. On 60 fresh hand-labelled comments they were "
    "83.5% right overall and 85% right on Hindi and Hinglish (NFR-10), but they catch only "
    "about 56% of negative comments, so negative shares are likely too low."
)

Kind = Literal["comment", "video"]
# Words that guess how many people think something. Counts come from code (the citations),
# so an answer using them is sent back. A plain superlative ("the most powerful") is fine.
COUNTING_WORDS = re.compile(
    r"\b(many|majority|few|several|numerous|countless|lots of|a lot of|significant number"
    r"|most (?:of the )?(?:people|users|owners|viewers|reviewers|commenters|buyers|customers))\b",
    re.IGNORECASE,
)


# --- the evidence for each topic -------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """One comment, or one reviewer's evidence quote, about a topic."""

    kind: Kind
    item_id: str  # comment_id, or the video_id for a reviewer quote
    video_id: str
    text: str
    sentiment: str  # about this topic
    likes: int = 0

    def link(self) -> str:
        base = f"https://www.youtube.com/watch?v={self.video_id}"
        return f"{base}&lc={self.item_id}" if self.kind == "comment" else base

    def to_record(self) -> dict[str, Any]:
        return {"kind": self.kind, "item_id": self.item_id, "video_id": self.video_id,
                "text": self.text, "sentiment": self.sentiment, "likes": self.likes}

    @staticmethod
    def from_record(record: dict[str, Any]) -> Source:
        kind = str(record["kind"])
        if kind not in ("comment", "video"):
            raise ValueError(f"unknown source kind {kind!r}")
        return Source("comment" if kind == "comment" else "video", str(record["item_id"]),
                      str(record["video_id"]), str(record["text"]),
                      str(record["sentiment"]), int(record["likes"]))


@dataclass(frozen=True)
class RedFlagItem:
    kind: Kind
    type: str
    text: str  # the comment, or the reviewer's evidence quote
    source: Source


@dataclass(frozen=True)
class Evidence:
    by_topic: dict[str, list[Source]]
    red_flags: list[RedFlagItem]
    skipped_files: int = 0


def _comment_sources(record: dict[str, Any], topic_map: TopicMap) -> tuple[
    list[tuple[str, Source]], list[RedFlagItem]
]:
    video_id = str(record["video_id"])
    found: list[tuple[str, Source]] = []
    flags: list[RedFlagItem] = []
    for row in record["comments"]:
        if row.get("status") != "ok":
            continue
        text = str(row["text"])
        likes = int(row.get("like_count") or 0)
        topics: dict[str, str] = {}
        for aspect in row.get("aspects") or []:
            topic = topic_map.lookup(norm(str(aspect["name"])))
            if topic is not None and topic != OTHER:
                topics.setdefault(topic, str(aspect["sentiment"]))
        cid = str(row["comment_id"])
        for topic, sentiment in topics.items():
            found.append((topic, Source("comment", cid, video_id, text, sentiment, likes)))
        if row.get("red_flag"):
            source = Source("comment", cid, video_id, text, str(row["sentiment"]), likes)
            flags.append(RedFlagItem("comment", str(row["red_flag"]), text, source))
    return found, flags


def _video_sources(record: dict[str, Any], topic_map: TopicMap) -> tuple[
    list[tuple[str, Source]], list[RedFlagItem]
]:
    if record.get("status") not in ("ok", "partial"):
        return [], []
    video_id = str(record["video_id"])
    combined = record["combined"]
    found: list[tuple[str, Source]] = []
    for aspect in combined.get("aspects") or []:
        topic = topic_map.lookup(norm(str(aspect["name"])))
        if topic is not None and topic != OTHER:
            found.append((topic, Source("video", video_id, video_id, str(aspect["evidence"]),
                                        str(aspect["sentiment"]))))
    flags = [
        RedFlagItem("video", str(flag["type"]), str(flag["evidence"]),
                    Source("video", video_id, video_id, str(flag["evidence"]), "negative"))
        for flag in combined.get("red_flags") or []
    ]
    return found, flags


def load_evidence(
    product: str, topic_map: TopicMap, extractions_dir: Path = DEFAULT_EXTRACTIONS_DIR
) -> Evidence:
    """Every comment and reviewer quote per standard topic ("other" and names the topics
    file does not know are left out), plus the red flags. Unreadable files are skipped."""
    by_topic: dict[str, list[Source]] = {}
    seen: set[tuple[str, Kind, str, str]] = set()
    red_flags: list[RedFlagItem] = []
    skipped = 0
    folder = extractions_dir / slugify(product)
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            reader = _comment_sources if path.name.endswith(COMMENTS_SUFFIX) else _video_sources
            found, flags = reader(record, topic_map)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("%s: skipped, not a readable extraction file (%s)", path,
                           type(exc).__name__)
            skipped += 1
            continue
        for topic, source in found:
            key = (topic, source.kind, source.item_id, source.text)
            if key not in seen:  # the same quote twice in one video counts once
                seen.add(key)
                by_topic.setdefault(topic, []).append(source)
        red_flags.extend(flags)
    return Evidence(by_topic, red_flags, skipped)


# --- choosing what to send ---------------------------------------------------------------


def _by_likes(sources: Iterable[Source]) -> list[Source]:
    return sorted(sources, key=lambda s: (-s.likes, s.item_id))


def select_comments(
    sources: Sequence[Source], cap: int = MAX_COMMENTS, floor: int = MIN_PER_SENTIMENT
) -> list[Source]:
    """Up to `cap` comments, most-liked first. When there are more, each sentiment first
    gets up to `floor` places, then the rest are shared by how many each has left, so a
    minority view (often the complaints, or the neutral requests) is never squeezed out."""
    comments = [s for s in sources if s.kind == "comment"]
    if len(comments) <= cap:
        return _by_likes(comments)
    groups: dict[str, list[Source]] = {}
    for source in _by_likes(comments):
        groups.setdefault(source.sentiment, []).append(source)
    take = {s: min(len(g), floor) for s, g in groups.items()}
    rest = cap - sum(take.values())
    while rest > 0:
        left = {s: len(groups[s]) - take[s] for s in sorted(groups) if len(groups[s]) > take[s]}
        if not left:
            break
        total_left = sum(left.values())
        for sentiment, count in left.items():
            extra = min(count, rest, max(1, rest * count // total_left))
            take[sentiment] += extra
            rest -= extra
            if rest == 0:
                break
    return _by_likes(s for sentiment, g in groups.items() for s in g[: take[sentiment]])


def select_reviewer_quotes(
    sources: Sequence[Source], cap: int = MAX_REVIEWER_QUOTES
) -> list[Source]:
    """Up to `cap` reviewer quotes: one from each video first, then a second, and so on."""
    per_video: dict[str, list[Source]] = {}
    for source in sources:
        if source.kind == "video":
            per_video.setdefault(source.video_id, []).append(source)
    chosen: list[Source] = []
    round_ = 0
    while len(chosen) < cap and any(len(q) > round_ for q in per_video.values()):
        for video_id in sorted(per_video):
            if len(per_video[video_id]) > round_ and len(chosen) < cap:
                chosen.append(per_video[video_id][round_])
        round_ += 1
    return chosen


def _cut_len(text: str) -> int:
    return min(len(" ".join(text.split())), prompts.MAX_SOURCE_CHARS + 6)


def build_sample(
    sources: Sequence[Source], budget: int = MAX_PROMPT_CHARS
) -> list[tuple[str, Source]]:
    """The numbered sources for one card: reviewer quotes (R1, ...) are kept, comments
    (C1, ...) are added most-liked first until the character budget is used."""
    reviewers = select_reviewer_quotes(sources)
    used = sum(_cut_len(s.text) for s in reviewers)
    comments: list[Source] = []
    for source in select_comments(sources):
        if comments and used + _cut_len(source.text) > budget:
            break
        comments.append(source)
        used += _cut_len(source.text)
    return [
        *((f"C{n}", s) for n, s in enumerate(comments, start=1)),
        *((f"R{n}", s) for n, s in enumerate(reviewers, start=1)),
    ]


def fingerprint(topic: str, sample: Sequence[tuple[str, Source]], version: str) -> str:
    """Changes when anything sent for the card changes (sources, wording, prompt)."""
    data = [version, topic, [(sid, s.kind, s.item_id, s.text) for sid, s in sample]]
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode("utf-8")).hexdigest()


# --- the form the LLM fills in, and the checks -----------------------------------------------


class _Form(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


def _trim(limit: int) -> Callable[[Any], Any]:
    # A 5th point is not wrong, only too much: keep the first ones instead of re-asking.
    def trim(value: Any) -> Any:
        return value[:limit] if isinstance(value, list) else value

    return trim


class CardPoint(_Form):
    text: str = Field(min_length=1, max_length=300,
                      description="One short, specific sentence in plain English.")
    sources: list[str] = Field(
        min_length=1, description="The IDs of all sources that say this, e.g. ['C3', 'R1']."
    )


class CardAnswer(_Form):
    summary: str = Field(
        min_length=1, max_length=800,
        description="2 or 3 sentences: how people feel about this topic and why.",
    )
    dislikes: list[CardPoint] = Field(default_factory=list,
                                      description=f"Why people are unhappy, at most {MAX_POINTS}.")
    likes: list[CardPoint] = Field(default_factory=list,
                                   description=f"What people praise, at most {MAX_POINTS}.")
    requests: list[CardPoint] = Field(
        default_factory=list,
        description=f"What people ask for or want to know, at most {MAX_REQUESTS}.",
    )

    _trim_dislikes = field_validator("dislikes", mode="before")(_trim(MAX_POINTS))
    _trim_likes = field_validator("likes", mode="before")(_trim(MAX_POINTS))
    _trim_requests = field_validator("requests", mode="before")(_trim(MAX_REQUESTS))


def card_json_schema() -> dict[str, Any]:
    return CardAnswer.model_json_schema()


@dataclass(frozen=True)
class Point:
    text: str
    sources: tuple[Source, ...]

    @property
    def comments(self) -> int:
        return sum(s.kind == "comment" for s in self.sources)

    @property
    def reviewers(self) -> int:
        return len({s.video_id for s in self.sources if s.kind == "video"})

    def quotes(self, want: str | None = None, count: int = QUOTES_PER_POINT) -> list[Source]:
        """The best comment, the best reviewer quote if there is one, then more comments.
        Best: labelled with the wanted sentiment (negative under complaints), then short
        enough to show whole (so the relevant part is never cut off), then most liked."""
        def best(source: Source) -> tuple[bool, bool, int, str]:
            return (want is not None and source.sentiment != want,
                    len(" ".join(source.text.split())) > QUOTE_CHARS, -source.likes,
                    source.item_id)

        comments = sorted((s for s in self.sources if s.kind == "comment"), key=best)
        reviewers = sorted((s for s in self.sources if s.kind == "video"), key=best)
        picked = [*comments[:1], *reviewers[:1]]
        picked += [s for s in comments[1:] if s not in picked]
        return picked[:count]


@dataclass(frozen=True)
class CheckedCard:
    summary: str
    dislikes: tuple[Point, ...]
    likes: tuple[Point, ...]
    requests: tuple[Point, ...]
    notes: tuple[str, ...] = ()


def _source_id(value: str) -> str:
    return value.strip().strip("[]()").strip().upper()


def check_points(answer: CardAnswer, sample: Sequence[tuple[str, Source]]) -> CheckedCard:
    """Keep only cited IDs that were sent, each once; drop points left with none. Words
    that guess how many people think something are sent back (`ExtractionFormatError`)."""
    texts = [("summary", answer.summary)] + [
        (label, p.text)
        for label, points in (("dislikes", answer.dislikes), ("likes", answer.likes),
                              ("requests", answer.requests))
        for p in points
    ]
    counting = [
        f"{label}: do not guess how many people say it (found {found.group(0)!r}); "
        "describe what they say instead"
        for label, text in texts
        if (found := COUNTING_WORDS.search(text))
    ]
    if counting:
        raise ExtractionFormatError(counting)
    known = dict(sample)
    notes: list[str] = []

    def check(points: Sequence[CardPoint], label: str) -> tuple[Point, ...]:
        kept: list[Point] = []
        for point in points:
            ids = list(dict.fromkeys(_source_id(s) for s in point.sources))
            unknown = [i for i in ids if i not in known]
            if unknown:
                notes.append(f"{label}: unknown source IDs dropped: {', '.join(unknown)}")
            valid = tuple(known[i] for i in ids if i in known)
            if valid:
                kept.append(Point(point.text, valid))
            else:
                notes.append(f"{label}: a point with no real source was dropped")
        return tuple(kept)

    return CheckedCard(
        answer.summary,
        check(answer.dislikes, "dislikes"),
        check(answer.likes, "likes"),
        check(answer.requests, "requests"),
        tuple(notes),
    )


# --- a saved card ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Card:
    topic: str
    checked: CheckedCard
    comments_sent: int
    comments_total: int
    reviewer_quotes_sent: int
    model: str
    prompt_version: str
    fingerprint: str
    created_at: str

    def to_record(self) -> dict[str, Any]:
        def points(items: Sequence[Point]) -> list[dict[str, Any]]:
            return [{"text": p.text, "sources": [s.to_record() for s in p.sources]}
                    for p in items]

        c = self.checked
        return {
            "topic": self.topic, "summary": c.summary, "dislikes": points(c.dislikes),
            "likes": points(c.likes), "requests": points(c.requests), "notes": list(c.notes),
            "comments_sent": self.comments_sent, "comments_total": self.comments_total,
            "reviewer_quotes_sent": self.reviewer_quotes_sent, "model": self.model,
            "prompt_version": self.prompt_version, "fingerprint": self.fingerprint,
            "created_at": self.created_at,
        }

    @staticmethod
    def from_record(record: dict[str, Any]) -> Card:
        def points(items: Any) -> tuple[Point, ...]:
            return tuple(
                Point(str(p["text"]), tuple(Source.from_record(s) for s in p["sources"]))
                for p in items
            )

        checked = CheckedCard(str(record["summary"]), points(record["dislikes"]),
                              points(record["likes"]), points(record["requests"]),
                              tuple(str(n) for n in record.get("notes", [])))
        return Card(str(record["topic"]), checked, int(record["comments_sent"]),
                    int(record["comments_total"]), int(record["reviewer_quotes_sent"]),
                    str(record["model"]), str(record["prompt_version"]),
                    str(record["fingerprint"]), str(record["created_at"]))


def load_cards(path: Path) -> dict[str, Card]:
    """Saved cards by topic; an unreadable file only means every card is written again."""
    if not path.is_file():
        return {}
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return {c["topic"]: Card.from_record(c) for c in record["cards"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("%s: not readable (%s); every card is written again", path,
                       type(exc).__name__)
        return {}


# --- one provider ------------------------------------------------------------------------------


@dataclass(frozen=True)
class CardOutcome:
    checked: CheckedCard
    replies: tuple[LLMReply, ...]

    @property
    def model(self) -> str:
        last = self.replies[-1]
        return f"{last.provider}:{last.model}"


class CardWriter:
    """Writes one topic card with one provider (prompt s1)."""

    def __init__(
        self,
        client: LLMClient,
        *,
        pacer: Pacer | None = None,
        timer: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
        max_format_retries: int = MAX_FORMAT_RETRIES,
        prompt_version: str = prompts.SUMMARY_PROMPT_VERSION,
    ) -> None:
        self._client = client
        self._pacer = pacer or Pacer(client.min_interval_s, timer=timer, sleep=sleep)
        self._sleep = sleep
        self._jitter = jitter
        self._max_format_retries = max_format_retries
        self._schema = card_json_schema()
        self._system = prompts.build_summary_system_prompt(self._schema, prompt_version)

    def write(
        self, product: str, topic: str, sample: Sequence[tuple[str, Source]]
    ) -> CardOutcome:
        user = prompts.build_summary_user_prompt(
            [(sid, s.text) for sid, s in sample], product=product, topic=topic
        )
        checked, replies = ask_until_valid(
            self._client,
            self._system,
            self._schema,
            user,
            lambda text: check_points(parse_json_form(CardAnswer, text), sample),
            source_id=f"card {topic}",
            pacer=self._pacer,
            sleep=self._sleep,
            jitter=self._jitter,
            max_format_retries=self._max_format_retries,
        )
        return CardOutcome(checked, replies)


# --- the report -------------------------------------------------------------------------------


def escape(text: str, limit: int | None = None) -> str:
    """One line of plain text, safe inside Markdown (no links, emphasis or HTML)."""
    line = " ".join(text.split())
    if limit is not None and len(line) > limit:
        line = line[:limit].rstrip() + "…"
    for ch in "\\`*_[]<>":
        line = line.replace(ch, "\\" + ch)
    return line


def _pct(value: float) -> str:
    return f"{value:.0%}"


def _counted(point: Point) -> str:
    parts = []
    if point.comments:
        parts.append(f"{point.comments} comment" + ("s" if point.comments != 1 else ""))
    if point.reviewers:
        parts.append(f"{point.reviewers} reviewer" + ("s" if point.reviewers != 1 else ""))
    return ", ".join(parts)


def _quote(source: Source) -> str:
    label = "comment" if source.kind == "comment" else "review"
    return f'"{escape(source.text, QUOTE_CHARS)}" ([{label}]({source.link()}))'


def _numbers_line(rows: list[dict[str, Any]], topic: str) -> str:
    part = split(rows, aspect=topic)
    audience = split(rows, aspect=topic, source="comment").total
    reviewers = split(rows, aspect=topic, source="video").total

    def neg(language: str) -> str:
        p = split(rows, aspect=topic, language=language)
        return "-" if p.total == 0 else f"{_pct(p.share('negative'))} negative ({p.total})"

    line = (
        f"**{part.total} opinions** · {_pct(part.share('positive'))} positive · "
        f"{_pct(part.share('neutral'))} neutral · {_pct(part.share('negative'))} negative · "
        f"audience {audience}, reviewers {reviewers} · English {neg('en')} · "
        f"Hindi {neg('hindi')}"
    )
    if part.few:
        line += f" · *fewer than {FEW} opinions: too few to trust the shares*"
    return line


def _points_block(title: str, points: Sequence[Point], want: str | None) -> list[str]:
    if not points:
        return []
    lines = [f"**{title}**", ""]
    for point in points:
        lines.append(f"- {escape(point.text)} ({_counted(point)})")
        lines += [f"  - {_quote(source)}" for source in point.quotes(want)]
    return [*lines, ""]


def headline(totals: Totals) -> list[str]:
    """Written by code from the counts: never by the LLM."""
    rows, overall = totals.aspect_rows, totals.overall_rows
    topics = [t for t in totals.topics() if t not in (OTHER, UNMAPPED)]
    parts = {t: split(rows, aspect=t) for t in topics}
    trusted = [t for t in topics if not parts[t].few]
    lines = []
    if topics:
        lines.append("- Most discussed: " + ", ".join(
            f"{t} ({parts[t].total})" for t in topics[:3]))
    for word, sentiment in (("criticised", "negative"), ("praised", "positive")):
        def rank(topic: str, sentiment: str = sentiment) -> tuple[float, str]:
            return (-parts[topic].share(sentiment), topic)

        ranked = sorted(trusted, key=rank)[:2]
        if ranked:
            lines.append(f"- Most {word} ({FEW}+ opinions): " + ", ".join(
                f"{t} {_pct(parts[t].share(sentiment))} {sentiment}" for t in ranked))
    audience, reviewers = split(overall, source="comment"), split(overall, source="video")
    if audience.total and reviewers.total:
        lines.append(
            f"- Reviewers vs audience: {_pct(reviewers.share('positive'))} of "
            f"{reviewers.total} video reviews are positive, against "
            f"{_pct(audience.share('positive'))} of {audience.total} comments"
        )
    return lines


GROUP_NAMES = {"sponsored": "Sponsored", "organic": "Organic", "unknown": "Unknown"}
SPONSOR_RULE_NOTE = (
    "Sponsorship is found by rules (FR-11) that look for a disclosure such as \"#ad\", "
    "\"sponsored\" or \"paid promotion\" in a video's title and description. Promotion that "
    "is not disclosed (for example a dealer's or a consultancy's plug) is not detected, so "
    "\"organic\" means \"no disclosure found\"."
)


def _split_cell(part: Split) -> str:
    if part.total == 0:
        return "none"
    return (f"{part.total}: {_pct(part.share('positive'))} positive · "
            f"{_pct(part.share('neutral'))} neutral · {_pct(part.share('negative'))} negative"
            + (" (few)" if part.few else ""))


def paid_vs_organic(totals: Totals) -> list[str]:
    """US-04: the reviewers' verdicts and the audience's comments, split by the video's
    sponsorship group (FR-11). Counted by code from the totals, never by the LLM."""
    overall = totals.overall_rows
    sponsored = int(totals.record["based_on"].get("sponsored_videos", 0))
    lines = ["## Paid vs organic reviews", ""]
    if sponsored == 0:
        lines += [
            "No video was found to be sponsored, so every review is counted as organic and "
            "there is nothing to compare.",
            "",
            SPONSOR_RULE_NOTE,
            "",
        ]
        return lines
    lines += [
        f"{sponsored} video{'s' if sponsored != 1 else ''} found to be sponsored. Reviews are "
        "each video's overall verdict; comments are the audience under those videos.",
        "",
        "| Group | Reviews | Audience comments |",
        "|---|---|---|",
    ]
    for group, name in GROUP_NAMES.items():
        reviews = split(overall, source="video", group=group)
        comments = split(overall, source="comment", group=group)
        if group == "unknown" and reviews.total + comments.total == 0:
            continue
        lines.append(f"| {name} | {_split_cell(reviews)} | {_split_cell(comments)} |")
    lines += [
        "",
        f"*'few' means under {FEW} opinions, too few to trust.* {SPONSOR_RULE_NOTE}",
        "",
    ]
    return lines


def _red_flag_lines(flags: Sequence[RedFlagItem]) -> list[str]:
    if not flags:
        return ["None reported.", ""]
    kinds: dict[str, int] = {}
    for flag in flags:
        kinds[flag.type] = kinds.get(flag.type, 0) + 1
    lines = [", ".join(f"{n} {t}" for t, n in sorted(kinds.items())) + ". Examples:", ""]
    ordered = sorted(flags, key=lambda f: (f.type != "safety", f.kind, -f.source.likes,
                                           f.source.item_id))
    lines += [f"- {flag.type}: {_quote(flag.source)}" for flag in ordered[:RED_FLAGS_SHOWN]]
    if len(flags) > RED_FLAGS_SHOWN:
        lines.append(f"- … and {len(flags) - RED_FLAGS_SHOWN} more")
    return [*lines, ""]


def render_report(
    product: str,
    totals: Totals,
    cards: dict[str, Card],
    missing: dict[str, str],
    red_flags: Sequence[RedFlagItem],
    now: datetime,
) -> str:
    based = totals.record["based_on"]
    days = [r["date"] for r in totals.overall_rows if r["date"]]
    lines = [
        f"# {escape(product)}: launch reception report",
        "",
        f"Made on {now.date().isoformat()} from {based['comments']} comments under "
        f"{based['videos_with_comments']} videos and {based['videos']} video reviews"
        + (f", published up to {max(days)}." if days else "."),
        "Numbers are counted by code; summaries are written by AI from the comments, and "
        "every point links to the comments and videos it is based on.",
        "",
        "## Headline",
        "",
        *headline(totals),
        "",
    ]
    topics = [t for t in totals.topics() if t not in (OTHER, UNMAPPED)]
    for topic in topics:
        lines += [f"## {escape(topic.capitalize())}", "", _numbers_line(totals.aspect_rows, topic),
                  ""]
        card = cards.get(topic)
        if card is None:
            reason = escape(missing.get(topic, "no comments to read"))
            lines += [f"*Summary not available this time: {reason}.*", ""]
            continue
        lines += [escape(card.checked.summary), ""]
        lines += _points_block("Why people are unhappy", card.checked.dislikes, "negative")
        lines += _points_block("What people like", card.checked.likes, "positive")
        lines += _points_block("What people ask for", card.checked.requests, None)
        lines += [
            f"*Based on {card.comments_sent} of {card.comments_total} comments and "
            f"{card.reviewer_quotes_sent} reviewer quotes. Counts under each point are the "
            "comments and reviewers it cites.*",
            "",
        ]
    other = split(totals.aspect_rows, aspect=OTHER).total
    unmapped = split(totals.aspect_rows, aspect=UNMAPPED).total
    lines += paid_vs_organic(totals)
    lines += ["## Red flags", "", *_red_flag_lines(red_flags)]
    lines += [
        "## How this was made, and its limits",
        "",
        "- An opinion is one comment's or one review's feeling about one topic. Reviewers "
        "(videos) and audience (comments) are counted separately.",
        f"- {ACCURACY_NOTE}",
        "- Summaries read a sample of each topic's comments (most-liked first, every "
        "sentiment included). Quotes are copied from the comments, never written by AI.",
        f"- Not shown as topics: {other} vague opinions ('other')"
        + (f" and {unmapped} not yet placed in a topic" if unmapped else "") + ".",
        f"- Sponsored videos found: {based['sponsored_videos']} (FR-11 rules; see "
        "\"Paid vs organic reviews\").",
        "",
    ]
    return "\n".join(lines)


# --- one run -------------------------------------------------------------------------------------


class NoTopicsFileError(ValueError):
    """`launch-radar topics` has not been run for this product yet."""


@dataclass(frozen=True)
class ReportResult:
    product: str
    path: Path
    cards_new: list[str]
    cards_reused: list[str]
    failed: dict[str, str]  # topic -> reason
    stopped: str
    notes: list[str] = field(default_factory=list)


def purge_old_reports(folder: Path, now: datetime, days: int = RETENTION_DAYS) -> int:
    """Delete report files last written more than `days` ago (NFR-07: they hold quotes)."""
    if not folder.is_dir():
        return 0
    cutoff = (now - timedelta(days=days)).timestamp()
    deleted = 0
    for path in folder.iterdir():
        if path.is_file() and path.stat().st_mtime < cutoff:
            path.unlink()
            deleted += 1
    return deleted


class ReportBuilder:
    def __init__(
        self,
        writers: Sequence[tuple[str, CardWriter]],
        *,
        extractions_dir: Path = DEFAULT_EXTRACTIONS_DIR,
        topics_dir: Path = DEFAULT_TOPICS_DIR,
        totals_dir: Path = DEFAULT_TOTALS_DIR,
        reports_dir: Path = DEFAULT_REPORTS_DIR,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        progress: Callable[[str], None] = lambda line: None,
    ) -> None:
        self._failover = Failover(writers)
        self._extractions_dir = extractions_dir
        self._topics_dir = topics_dir
        self._totals_dir = totals_dir
        self._reports_dir = reports_dir
        self._clock = clock
        self._progress = progress

    def run(self, product: str) -> ReportResult:
        """Refresh the totals, write or reuse each topic card, and save the report.
        Raises `totals.NothingToCountError`, `NoTopicsFileError` or `ValueError`."""
        now = self._clock()
        folder = self._reports_dir / slugify(product)
        purge_old_reports(folder, now)
        totals = build_totals(product, extractions_dir=self._extractions_dir,
                              topics_dir=self._topics_dir, totals_dir=self._totals_dir,
                              clock=self._clock)
        topic_map = load_topic_map(self._topics_dir / f"{slugify(product)}.json")
        if topic_map is None:
            raise NoTopicsFileError(f"no topics file for {product!r} yet")
        evidence = load_evidence(product, topic_map, self._extractions_dir)
        saved = load_cards(folder / CARDS_FILE)

        cards: dict[str, Card] = {}
        new: list[str] = []
        reused: list[str] = []
        failed: dict[str, str] = {}
        stopped = ""
        topics = [t for t in totals.topics() if t not in (OTHER, UNMAPPED)]
        for number, topic in enumerate(topics, start=1):
            label = f"[{number}/{len(topics)}] {topic}"
            sources = evidence.by_topic.get(topic, [])
            sample = build_sample(sources)
            if not sample:
                self._progress(f"{label}: nothing to read")
                continue
            mark = fingerprint(topic, sample, prompts.SUMMARY_PROMPT_VERSION)
            if topic in saved and saved[topic].fingerprint == mark:
                cards[topic] = saved[topic]
                reused.append(topic)
                self._progress(f"{label}: unchanged, saved card reused")
                continue
            if stopped:
                failed[topic] = f"every AI provider is out ({stopped})"
                continue
            def task(
                writer: CardWriter,
                topic: str = topic,
                sample: list[tuple[str, Source]] = sample,
            ) -> CardOutcome:
                return writer.write(product, topic, sample)

            try:
                outcome = self._failover.call(f"card {topic}", task)
            except AllProvidersDownError as exc:
                stopped = str(exc)
                failed[topic] = f"every AI provider is out ({stopped})"
                self._progress(f"{label}: not done, {stopped}")
                continue
            except LLMError as exc:
                failed[topic] = str(exc)
                logger.warning("card %s failed: %s", topic, exc)
                self._progress(f"{label}: failed, {exc}")
                continue
            comments = sum(s.kind == "comment" for s in sources)
            cards[topic] = Card(
                topic, outcome.checked, sum(s.kind == "comment" for _, s in sample), comments,
                sum(s.kind == "video" for _, s in sample), outcome.model,
                prompts.SUMMARY_PROMPT_VERSION, mark, now.isoformat(),
            )
            new.append(topic)
            self._progress(f"{label}: new card ({outcome.model})")

        write_json(folder / CARDS_FILE, {
            "schema": CARDS_SCHEMA_VERSION, "product": product, "created_at": now.isoformat(),
            "cards": [cards[t].to_record() for t in topics if t in cards],
        })
        path = folder / f"{now.date().isoformat()}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            render_report(product, totals, cards, failed, evidence.red_flags, now),
            encoding="utf-8",
        )
        notes = list(totals.notes)
        notes += [f"{t}: {n}" for t in topics if t in cards for n in cards[t].checked.notes]
        if evidence.skipped_files:
            notes.append(f"{evidence.skipped_files} unreadable files were skipped (see the log)")
        return ReportResult(product, path, new, reused, failed, stopped, notes)


def default_report_builder(
    settings: Settings, progress: Callable[[str], None]
) -> ReportBuilder:
    writers = [
        (choice.provider, CardWriter(make_client(choice, settings)))
        for choice in available_providers(settings, REPORT_PROVIDERS)
    ]
    return ReportBuilder(writers, progress=progress)
