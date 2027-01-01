"""M3: does the LLM read a review video the way a person does? (video scoring, D2)

Two steps, both free (no LLM call):
    python -m launch_radar.videoscore save    # checked draft labels -> eval/labels/
    python -m launch_radar.videoscore         # score the saved extractions against them

The answer key is feature-level: for each of the 10 comparison videos, every feature the
reviewer judged ("city mileage", "no ventilated seats"), in our own words, with a standard
topic (from the product's topic mapping, FR-15) and a sentiment. `save` reads the hand-checked
draft (`data/eval/labelling/video_labels_draft.json`) and writes:
- `eval/labels/video_aspects.csv`: video_id, product, aspect, topic, sentiment
- `eval/labels/videos.csv`: video_id, product, language, overall, and topic_1..3 = the three
  topics with the most labelled features (ties: first labelled).
Both hold our own short wording only, never YouTube text, so they are committed.

Scoring compares, per video, two sets of (topic, sentiment) "opinions": the answer key's,
and the extraction's saved in the database (ADR-0003), each aspect name mapped through the
product's topic mapping. Words never have to match, only topics. Topic `other` is
left out on both sides (it holds vague names like "overall" and "video"); a name the
mapping does not know counts as `unmapped`, which never matches.

Written to data/eval/videoscore-<UTC time>/:
- report.md: numbers and video IDs only, safe to copy into docs/.
- mistakes.md: every miss and extra, with the extraction's quotes (YouTube text), local only.
data/ is gitignored, and these folders are deleted after 30 days (NFR-07).

Exit codes: 0 done; 2 used wrongly (no draft or answer key, unchecked or broken labels, no
extraction for any answer-key video, or no usable database).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from launch_radar.compare import DEFAULT_EVAL_DIR, FOLDER_TIME_FORMAT, purge_old_evals
from launch_radar.config import Settings
from launch_radar.db import DatabaseError
from launch_radar.db.store import OpenStore, open_store
from launch_radar.evaluate import wilson
from launch_radar.goldset import (
    DEFAULT_LABELS_DIR,
    DEFAULT_SHEETS_DIR,
    VIDEO_LABEL_COLUMNS,
    write_csv,
)
from launch_radar.topics import OTHER, TopicMap, TopicReader, load_topic_map, norm
from launch_radar.totals import UNMAPPED

DEFAULT_DRAFT = DEFAULT_SHEETS_DIR / "video_labels_draft.json"
FOLDER_PREFIX = "videoscore-"
SENTIMENTS = ("positive", "neutral", "negative")
ASPECT_COLUMNS = ("video_id", "product", "aspect", "topic", "sentiment")
MAX_ASPECT_CHARS = 80  # our own short wording; a longer text is probably a pasted quote
# labelled_by must say a person labelled or checked the video ("awaiting ... check" is not)
CHECKED = ("human", "claude, checked by human")
SCORED_STATUSES = ("ok", "partial")

Opinion = tuple[str, str]  # (standard topic, sentiment)


class UsageError(Exception):
    """Exit code 2: missing or broken input."""


# --- 1. the answer key --------------------------------------------------------------


@dataclass(frozen=True)
class GoldVideo:
    video_id: str
    product: str
    language: str
    overall: str


@dataclass(frozen=True)
class GoldAspect:
    video_id: str
    product: str
    aspect: str
    topic: str
    sentiment: str


@dataclass(frozen=True)
class SaveResult:
    videos: int
    aspects: int
    problems: list[str]


class ScoreStore(TopicReader, Protocol):
    """The part of `db.store.Store` that scoring uses."""

    def load_extractions(self, product: str) -> list[dict[str, Any]]: ...


class VideoRecords:
    """The saved video extractions, loaded once per product."""

    def __init__(self, store: ScoreStore) -> None:
        self._store = store
        self._products: dict[str, dict[str, dict[str, Any]]] = {}

    def get(self, product: str, video_id: str) -> dict[str, Any] | None:
        if product not in self._products:
            self._products[product] = {
                str(r["video_id"]): r for r in self._store.load_extractions(product)
                if r["source_type"] == "video"
            }
        return self._products[product].get(video_id)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def top_topics(aspects: Iterable[GoldAspect], k: int = 3) -> list[str]:
    """The k topics with the most labelled features (not `other`); ties: first labelled."""
    counts: Counter[str] = Counter()
    order: dict[str, int] = {}
    for a in aspects:
        if a.topic != OTHER:
            counts[a.topic] += 1
            order.setdefault(a.topic, len(order))
    ranked = sorted(counts, key=lambda t: (-counts[t], order[t]))[:k]
    return ranked + [""] * (k - len(ranked))


def read_draft(
    draft: dict[str, Any], store: ScoreStore
) -> tuple[list[GoldVideo], list[GoldAspect], list[str]]:
    """Check the draft labels. Every video must be checked by a person, every feature needs
    a topic and a sentiment, and the language comes from the video's extraction."""
    videos: list[GoldVideo] = []
    aspects: list[GoldAspect] = []
    problems: list[str] = []
    records = VideoRecords(store)
    entries = draft.get("videos")
    if not isinstance(entries, dict) or not entries:
        return [], [], ["the draft has no videos"]
    for video_id, entry in entries.items():
        where = f"video {entry.get('n', '?')} ({video_id})"
        product = str(entry.get("product") or "")
        overall = str(entry.get("overall") or "")
        if str(entry.get("labelled_by", "")).strip().lower() not in CHECKED:
            problems.append(f"{where}: not checked by a person yet (labelled_by)")
        if not product:
            problems.append(f"{where}: no product")
        if overall not in SENTIMENTS:
            problems.append(f"{where}: '{overall}' is not an overall label")
        record = records.get(product, video_id)
        language = str(record.get("language", "")) if record else ""
        if not language:
            problems.append(f"{where}: no extraction to read the language from")
        mine: list[GoldAspect] = []
        for i, item in enumerate(entry.get("aspects") or [], start=1):
            words = " ".join(str(item.get("words") or "").split())
            topic = norm(str(item.get("topic") or ""))
            sentiment = str(item.get("sentiment") or "")
            if not words or len(words) > MAX_ASPECT_CHARS:
                problems.append(f"{where} feature {i}: wording empty or over "
                                f"{MAX_ASPECT_CHARS} characters")
            if not topic:
                problems.append(f"{where} feature {i} ({words}): no topic")
            if sentiment not in SENTIMENTS:
                problems.append(f"{where} feature {i} ({words}): '{sentiment}' is not a label")
            mine.append(GoldAspect(video_id, product, words, topic, sentiment))
        if not mine:
            problems.append(f"{where}: no features labelled")
        videos.append(GoldVideo(video_id, product, language, overall))
        aspects.extend(mine)
    return videos, aspects, problems


def save(draft_path: Path, labels_dir: Path, store: ScoreStore) -> SaveResult:
    """Write the answer key if the whole draft is valid; otherwise write nothing."""
    draft = _read_json(draft_path)
    if draft is None:
        raise UsageError(f"no readable draft labels at {draft_path}")
    videos, aspects, problems = read_draft(draft, store)
    if not problems:
        by_video: dict[str, list[GoldAspect]] = defaultdict(list)
        for a in aspects:
            by_video[a.video_id].append(a)
        write_csv(labels_dir / "videos.csv", VIDEO_LABEL_COLUMNS, [
            (v.video_id, v.product, v.language, v.overall, *top_topics(by_video[v.video_id]))
            for v in videos
        ], excel=False)
        write_csv(labels_dir / "video_aspects.csv", ASPECT_COLUMNS, [
            (a.video_id, a.product, a.aspect, a.topic, a.sentiment) for a in aspects
        ], excel=False)
    return SaveResult(len(videos), len(aspects), problems)


def _rows(path: Path, needed: Sequence[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise UsageError(f"no answer key at {path}. Run: python -m launch_radar.videoscore save")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(c not in rows[0] for c in needed):
        raise UsageError(f"{path} is empty or lacks the columns {', '.join(needed)}")
    return rows


def load_gold(labels_dir: Path) -> tuple[list[GoldVideo], list[GoldAspect]]:
    videos = [
        GoldVideo(r["video_id"], r["product"], r["language"], r["overall"])
        for r in _rows(labels_dir / "videos.csv", ("video_id", "product", "language", "overall"))
        if r["overall"]
    ]
    aspects = [
        GoldAspect(r["video_id"], r["product"], r["aspect"], r["topic"], r["sentiment"])
        for r in _rows(labels_dir / "video_aspects.csv", ASPECT_COLUMNS)
    ]
    return videos, aspects


# --- 2. what the LLM said -------------------------------------------------------------


@dataclass(frozen=True)
class AIAspect:
    name: str
    topic: str
    sentiment: str
    evidence: str


@dataclass(frozen=True)
class AIVideo:
    video_id: str
    overall: str
    prompt_version: str
    aspects: list[AIAspect]


def load_ai(record: dict[str, Any], topic_map: TopicMap | None) -> AIVideo:
    """The extraction's view of one video, each aspect name mapped to a standard topic."""
    combined = record.get("combined") or {}
    aspects = []
    for item in combined.get("aspects") or []:
        name = str(item.get("name", ""))
        topic = (topic_map.lookup(name) if topic_map else None) or UNMAPPED
        aspects.append(AIAspect(name, topic, str(item.get("sentiment", "")),
                                str(item.get("evidence", ""))))
    return AIVideo(str(record.get("video_id", "")), str(combined.get("overall_sentiment", "")),
                   str(record.get("prompt_version", "")), aspects)


# --- 3. scores ----------------------------------------------------------------------


def opinions(pairs: Iterable[Opinion]) -> set[Opinion]:
    """(topic, sentiment) pairs, once each, without the catch-all `other` topic."""
    return {(t, s) for t, s in pairs if t != OTHER}


@dataclass(frozen=True)
class VideoScore:
    gold: GoldVideo
    ai: AIVideo
    gold_opinions: set[Opinion]
    ai_opinions: set[Opinion]

    @property
    def gold_topics(self) -> set[str]:
        return {t for t, _ in self.gold_opinions}

    @property
    def ai_topics(self) -> set[str]:
        return {t for t, _ in self.ai_opinions}

    @property
    def found(self) -> set[Opinion]:
        return self.gold_opinions & self.ai_opinions

    @property
    def missed(self) -> set[Opinion]:
        return self.gold_opinions - self.ai_opinions

    @property
    def extra(self) -> set[Opinion]:
        return self.ai_opinions - self.gold_opinions

    @property
    def wrong_sentiment(self) -> set[Opinion]:
        """Missed opinions whose topic the LLM did mention, with another sentiment."""
        return {(t, s) for t, s in self.missed if t in self.ai_topics}


def score_video(gold: GoldVideo, aspects: Sequence[GoldAspect], ai: AIVideo) -> VideoScore:
    return VideoScore(
        gold, ai,
        opinions((a.topic, a.sentiment) for a in aspects),
        opinions((a.topic, a.sentiment) for a in ai.aspects),
    )


@dataclass(frozen=True)
class Share:
    hits: int
    n: int

    @property
    def value(self) -> float:
        return self.hits / self.n if self.n else 0.0

    def text(self) -> str:
        if not self.n:
            return "–"
        low, high = wilson(self.hits, self.n)
        return f"{self.value * 100:.0f}% ({self.hits}/{self.n}, {low * 100:.0f}–{high * 100:.0f}%)"


@dataclass(frozen=True)
class Summary:
    videos: int
    overall: Share
    topic_recall: Share
    topic_precision: Share
    recall: Share
    precision: Share
    recall_by: dict[str, Share] = field(default_factory=dict)
    precision_by: dict[str, Share] = field(default_factory=dict)
    topic_missed: int = 0
    wrong_sentiment: int = 0

    @property
    def f1(self) -> float:
        p, r = self.precision.value, self.recall.value
        return 2 * p * r / (p + r) if p + r else 0.0


def summarise(scores: Sequence[VideoScore]) -> Summary:
    def total(get: Callable[[VideoScore], int]) -> int:
        return sum(get(s) for s in scores)

    def by(sentiment: str, side: Callable[[VideoScore], set[Opinion]]) -> Share:
        return Share(
            total(lambda s: sum(o[1] == sentiment for o in s.found)),
            total(lambda s: sum(o[1] == sentiment for o in side(s))),
        )

    wrong = total(lambda s: len(s.wrong_sentiment))
    return Summary(
        videos=len(scores),
        overall=Share(total(lambda s: s.gold.overall == s.ai.overall), len(scores)),
        topic_recall=Share(total(lambda s: len(s.gold_topics & s.ai_topics)),
                           total(lambda s: len(s.gold_topics))),
        topic_precision=Share(total(lambda s: len(s.gold_topics & s.ai_topics)),
                              total(lambda s: len(s.ai_topics))),
        recall=Share(total(lambda s: len(s.found)), total(lambda s: len(s.gold_opinions))),
        precision=Share(total(lambda s: len(s.found)), total(lambda s: len(s.ai_opinions))),
        recall_by={x: by(x, lambda s: s.gold_opinions) for x in SENTIMENTS},
        precision_by={x: by(x, lambda s: s.ai_opinions) for x in SENTIMENTS},
        topic_missed=total(lambda s: len(s.missed)) - wrong,
        wrong_sentiment=wrong,
    )


def score_all(
    videos: Sequence[GoldVideo],
    aspects: Sequence[GoldAspect],
    store: ScoreStore,
) -> tuple[list[VideoScore], list[tuple[GoldVideo, str]]]:
    """Scores for every answer-key video with a usable extraction, and the others with why."""
    by_video: dict[str, list[GoldAspect]] = defaultdict(list)
    for a in aspects:
        by_video[a.video_id].append(a)
    records = VideoRecords(store)
    maps: dict[str, TopicMap | None] = {}
    scores: list[VideoScore] = []
    skipped: list[tuple[GoldVideo, str]] = []
    for video in videos:
        record = records.get(video.product, video.video_id)
        if record is None:
            skipped.append((video, "no extraction saved"))
            continue
        if record.get("status") not in SCORED_STATUSES:
            skipped.append((video, f"extraction status {record.get('status')!r}"))
            continue
        if video.product not in maps:
            maps[video.product] = load_topic_map(store, video.product)
        topic_map = maps[video.product]
        if topic_map is None:
            raise UsageError(f"no topics for {video.product}. Run: launch-radar topics "
                             f"\"{video.product}\"")
        scores.append(score_video(video, by_video[video.video_id], load_ai(record, topic_map)))
    return scores, skipped


# --- 4. output ----------------------------------------------------------------------


def _groups(scores: Sequence[VideoScore]) -> list[tuple[str, list[VideoScore]]]:
    groups = [
        ("All", list(scores)),
        ("English", [s for s in scores if s.gold.language == "en"]),
        ("Hindi", [s for s in scores if s.gold.language in ("hi", "hinglish")]),
    ]
    for product in dict.fromkeys(s.gold.product for s in scores):
        groups.append((product, [s for s in scores if s.gold.product == product]))
    return [(name, members) for name, members in groups if members]


def render_report(
    scores: Sequence[VideoScore],
    skipped: Sequence[tuple[GoldVideo, str]],
    gold_aspects: Sequence[GoldAspect],
    created: datetime,
) -> str:
    """Numbers and video IDs only: no quote, title or comment, so it may go into docs/."""
    summary = summarise(scores)
    versions = sorted({s.ai.prompt_version for s in scores})
    other = sum(a.topic == OTHER for a in gold_aspects)
    unmapped = sum(a.topic == UNMAPPED for s in scores for a in s.ai.aspects)
    lines = [
        "# Video scoring: LLM vs the answer key",
        "",
        f"Created: {created:%Y-%m-%d %H:%M} UTC. Videos scored: {len(scores)}"
        f" (skipped: {len(skipped)}). Transcript prompt: {', '.join(versions) or '–'}.",
        "No LLM call: the saved extractions are scored. Baseline only, no pass bar yet.",
        "",
        "An *opinion* is one (standard topic, sentiment) pair per video, e.g. mileage "
        "negative. Words never have to match, only topics. The `other` topic is left out "
        f"on both sides ({other} answer-key features were `other`); "
        f"{unmapped} LLM aspect name(s) had no standard topic (`unmapped`).",
        "Percentages show the 95% range (Wilson) in brackets: 10 videos are a small sample.",
        "",
        "| Group | Videos | Overall label | Topics found | Topics right | "
        "Opinions found (recall) | Opinions right (precision) | F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, members in _groups(scores):
        g = summarise(members)
        lines.append(
            f"| {name} | {g.videos} | {g.overall.text()} | {g.topic_recall.text()} | "
            f"{g.topic_precision.text()} | {g.recall.text()} | {g.precision.text()} | "
            f"{g.f1 * 100:.0f}% |"
        )
    lines += [
        "",
        "- *Topics found*: of the topics the answer key has per video, how many the LLM "
        "mentioned at all. *Topics right*: of the LLM's topics, how many the answer key has.",
        "- *Overall label*: every answer-key video is positive, so this column says little.",
        "",
        "## By sentiment (all videos)",
        "",
        "| Sentiment | Found (recall) | Right (precision) |",
        "|---|---|---|",
    ]
    for x in SENTIMENTS:
        lines.append(f"| {x} | {summary.recall_by[x].text()} | {summary.precision_by[x].text()} |")
    lines += [
        "",
        f"Missed opinions: {summary.topic_missed} where the LLM did not mention the topic, "
        f"{summary.wrong_sentiment} where it mentioned the topic with another sentiment.",
        "",
        "## Per video",
        "",
        "| Video | Product | Language | Answer key | LLM | Found | Missed | Extra |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in scores:
        lines.append(
            f"| {s.gold.video_id} | {s.gold.product} | {s.gold.language} | "
            f"{len(s.gold_opinions)} opinions ({s.gold.overall}) | "
            f"{len(s.ai_opinions)} opinions ({s.ai.overall}) | {len(s.found)} | "
            f"{len(s.missed)} | {len(s.extra)} |"
        )
    if skipped:
        lines += ["", "## Not scored", ""]
        lines += [f"- {v.video_id} ({v.product}): {why}" for v, why in skipped]
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return " ".join(text.replace("|", "/").split())


def render_mistakes(scores: Sequence[VideoScore], gold_aspects: Sequence[GoldAspect]) -> str:
    """Every miss and extra, with the LLM's quotes (YouTube text: keep local)."""
    words: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for gold in gold_aspects:
        words[(gold.video_id, gold.topic, gold.sentiment)].append(gold.aspect)
    lines = ["# Video scoring: misses and extras", "",
             "Holds quotes from the videos: do not copy into docs/ (NFR-07).", ""]
    for s in scores:
        vid = s.gold.video_id
        lines += [f"## {vid} ({s.gold.product}, {s.gold.language})", ""]
        quotes: dict[str, list[AIAspect]] = defaultdict(list)
        for a in s.ai.aspects:
            quotes[a.topic].append(a)
        rows = ["| | Topic | Sentiment | Answer key | LLM said |", "|---|---|---|---|---|"]
        for topic, sentiment in sorted(s.missed):
            said = "; ".join(f"{a.name} = {a.sentiment}: \"{a.evidence}\""
                             for a in quotes.get(topic, [])) or "–"
            rows.append(f"| missed | {topic} | {sentiment} | "
                        f"{_cell(', '.join(words[(vid, topic, sentiment)]))} | {_cell(said)} |")
        for topic, sentiment in sorted(s.extra):
            said = "; ".join(f"{a.name}: \"{a.evidence}\"" for a in quotes.get(topic, [])
                             if a.sentiment == sentiment)
            mine = "; ".join(f"{x} = {', '.join(words[(vid, topic, x)])}" for x in SENTIMENTS
                             if words.get((vid, topic, x))) or "–"
            rows.append(f"| extra | {topic} | {sentiment} | {_cell(mine)} | {_cell(said)} |")
        lines += (rows if len(rows) > 2 else ["No misses or extras."]) + [""]
    return "\n".join(lines)


# --- command line -------------------------------------------------------------------


def main(
    argv: Sequence[str] | None = None,
    *,
    draft: Path = DEFAULT_DRAFT,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    eval_dir: Path = DEFAULT_EVAL_DIR,
    load_settings: Callable[[], Settings] = Settings.from_env,
    open_store: OpenStore = open_store,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    out: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m launch_radar.videoscore",
        description="Score the saved video extractions against the feature-level answer key "
                    "(no LLM call). 'save' first turns the checked draft into the answer key.",
    )
    parser.add_argument("command", nargs="?", choices=("score", "save"), default="score")
    args = parser.parse_args(argv)
    try:
        if args.command == "save":
            with open_store(load_settings()) as store:
                result = save(draft, labels_dir, store)
            for problem in result.problems:
                out(f"Problem: {problem}")
            if result.problems:
                out("Nothing saved: fix the draft and run again.")
                return 2
            out(f"Saved {result.videos} videos and {result.aspects} features to {labels_dir}")
            return 0
        videos, aspects = load_gold(labels_dir)
        with open_store(load_settings()) as store:
            scores, skipped = score_all(videos, aspects, store)
    except (UsageError, DatabaseError) as exc:
        out(f"Error: {exc}")
        return 2
    for video, why in skipped:
        out(f"Not scored: {video.video_id} ({video.product}): {why}")
    if not scores:
        out("Error: none of the answer-key videos has an extraction to score")
        return 2
    now = clock()
    for folder in purge_old_evals(eval_dir, now, prefix=FOLDER_PREFIX):
        out(f"Deleted old video scoring folder {folder}")
    folder = eval_dir / f"{FOLDER_PREFIX}{now:{FOLDER_TIME_FORMAT}}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.md").write_text(render_report(scores, skipped, aspects, now),
                                      encoding="utf-8")
    (folder / "mistakes.md").write_text(render_mistakes(scores, aspects), encoding="utf-8")
    s = summarise(scores)
    out(f"Videos {s.videos}: opinions found {s.recall.text()}, right {s.precision.text()}; "
        f"complaints found {s.recall_by['negative'].text()}")
    out(f"Report (numbers only): {folder / 'report.md'}")
    out(f"Misses and extras (for your look): {folder / 'mistakes.md'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
