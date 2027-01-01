"""M3: merge free-form topic names into a few standard topics per product (FR-15, ADR-0006).

The LLM writes topic names freely ("mileage", "fuel efficiency", "looks", "front design"),
so before anything can be counted or summarised, names that mean the same thing need one
standard name. This is ADR-0006's second pass:

1. `collect_names()` counts every topic name in the product's saved extractions: video
   aspects and comment topics.
2. The LLM gets only the names and their counts (never comment text or titles) and groups
   them into 6 to 10 standard topics, plus "other" for vague names (prompt t1).
3. `check_grouping()` checks the answer in code. Small slips are fixed and noted (a
   forgotten name goes to "other", an invented one is dropped, a name in two topics keeps
   the first); real problems (wrong number of topics, many names forgotten) are sent back
   to the LLM with `llm.ask_until_valid()`.
4. The mapping is saved in the database (`topic_map`, ADR-0003). A wrong grouping is fixed
   with `launch-radar topics "iPhone 17" --move NAME TOPIC` (`move_names()`). Extractions are
   never rewritten: the mapping is applied when data is read.

Stable names (so weekly trends do not break): a later run sends only the names the saved
mapping does not know yet, and the LLM must fit them into the existing topics. `fresh=True`
groups everything from scratch.

The mapping holds only English topic names, never YouTube text, so it is not purged.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from launch_radar import prompts
from launch_radar.config import Settings
from launch_radar.extract import (
    COMMENT_BACKUP,
    MAIN,
    ProviderChoice,
    available_providers,
    make_client,
)
from launch_radar.extraction import MAX_ASPECT_NAME_CHARS, ExtractionFormatError, parse_json_form
from launch_radar.llm import (
    MAX_FORMAT_RETRIES,
    Failover,
    LLMClient,
    LLMReply,
    Pacer,
    ask_until_valid,
)

TOPICS_SCHEMA_VERSION = 1
OTHER = "other"  # reserved: vague names that fit no standard topic
MIN_TOPICS = 6  # FR-15
MAX_TOPICS = 10
SMALL_DATA_NAMES = 10  # with fewer different names, fewer than MIN_TOPICS are allowed
MAX_LISTED = 30  # names quoted in one problem line sent back to the LLM
# One call per product, so the main provider may think hard: in real tests "high" kept
# common buying reasons (mileage, build quality) as their own topics and forgot no names,
# where "low" often did not. Groq answered empty with its default thinking, so it thinks
# little, as for comments.
TOPIC_MAIN = ProviderChoice("main", MAIN.provider, MAIN.model, thinking_level="high")
TOPIC_PROVIDERS: tuple[ProviderChoice, ...] = (TOPIC_MAIN, COMMENT_BACKUP)


def norm(name: str) -> str:
    """Topic names are compared lowercase with single spaces, as the forms store them."""
    return " ".join(name.lower().split())


# --- 1. counting the names ---------------------------------------------------------


def _names_in(record: dict[str, Any]) -> list[str]:
    if record["source_type"] == "comments":
        return [
            str(aspect["name"])
            for row in record["comments"]
            if row["status"] == "ok"
            for aspect in row["aspects"]
        ]
    if record["status"] not in ("ok", "partial"):
        return []
    return [str(aspect["name"]) for aspect in record["combined"]["aspects"]]


def collect_names(extractions: Iterable[dict[str, Any]]) -> Counter[str]:
    """How often each topic name was used in a product's saved videos and comments
    (`Store.load_extractions`). Failed videos and comments are left out."""
    counts: Counter[str] = Counter()
    for record in extractions:
        counts.update(n for n in (norm(name) for name in _names_in(record)) if n)
    return counts


def topic_range(name_count: int) -> tuple[int, int]:
    """How many standard topics to ask for: 6 to 10, fewer when there are few names."""
    if name_count < SMALL_DATA_NAMES:
        return 1, max(1, min(MAX_TOPICS, name_count))
    return MIN_TOPICS, MAX_TOPICS


# --- 2. the form the LLM fills in ----------------------------------------------------


class _Form(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class TopicGroup(_Form):
    name: str = Field(
        min_length=1,
        description="The standard topic: plain lowercase English, 1 to 3 words, e.g. 'price'.",
    )
    members: list[str] = Field(
        description="The given names that belong to this topic, copied exactly."
    )

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        value = norm(value)
        if len(value) > MAX_ASPECT_NAME_CHARS:
            raise ValueError(f"topic name must be at most {MAX_ASPECT_NAME_CHARS} characters")
        return value


class TopicGrouping(_Form):
    topics: list[TopicGroup] = Field(description="The standard topics, most used first.")
    other: list[str] = Field(
        default_factory=list,
        description="Given names that are vague or not about a part of the product.",
    )


def topic_grouping_json_schema() -> dict[str, Any]:
    return TopicGrouping.model_json_schema()


# --- 3. checking the answer ------------------------------------------------------------


@dataclass(frozen=True)
class Grouping:
    """A checked answer: every given name is in exactly one topic or in `other`."""

    topics: dict[str, list[str]]  # standard name -> member names, in the LLM's order
    other: list[str]
    notes: list[str] = field(default_factory=list)  # small slips that were fixed


def _listed(names: Sequence[str]) -> str:
    shown = ", ".join(repr(n) for n in names[:MAX_LISTED])
    return shown + (f" and {len(names) - MAX_LISTED} more" if len(names) > MAX_LISTED else "")


def check_grouping(
    answer: TopicGrouping,
    names: Sequence[str],
    *,
    min_topics: int = 0,
    max_topics: int | None = None,
    allowed_topics: Collection[str] | None = None,
) -> Grouping:
    """Check the LLM's grouping of `names`.

    Fixed and noted: names not in the list (dropped), a name placed twice (first place
    kept), a few forgotten names (moved to "other"), topics left empty (dropped), a topic
    called "other" (its names join the "other" list).
    Raised as `ExtractionFormatError`, so the LLM is asked again: a repeated topic, a topic
    outside `allowed_topics`, a number of topics outside `min_topics`..`max_topics`, or
    more forgotten names than a few.
    """
    given = [norm(n) for n in names]
    wanted = set(given)
    problems: list[str] = []
    notes: list[str] = []

    topic_names = [group.name for group in answer.topics if group.name != OTHER]
    repeated = sorted({n for n in topic_names if topic_names.count(n) > 1})
    if repeated:
        problems.append(f"topics: each topic must appear once; repeated: {_listed(repeated)}")
    if allowed_topics is not None:
        allowed = {norm(t) for t in allowed_topics}
        unknown = [n for n in dict.fromkeys(topic_names) if n not in allowed]
        if unknown:
            problems.append(
                f"topics: {_listed(unknown)} not an existing topic; use only "
                f"{_listed(sorted(allowed))}, or put the names in 'other'"
            )

    placed: set[str] = set()
    invented: list[str] = []
    twice: list[str] = []

    def take(members: Iterable[str]) -> list[str]:
        kept: list[str] = []
        for member in (norm(m) for m in members):
            if member not in wanted:
                invented.append(member)
            elif member in placed:
                twice.append(member)
            else:
                placed.add(member)
                kept.append(member)
        return kept

    topics: dict[str, list[str]] = {}
    named_other: list[str] = []
    for group in answer.topics:
        if group.name == OTHER:
            named_other.extend(group.members)
            continue
        members = take(group.members)
        if members:
            topics.setdefault(group.name, []).extend(members)
        else:
            notes.append(f"topic '{group.name}' had no usable names and was left out")
    other = take([*answer.other, *named_other])
    if named_other:
        notes.append(f"a topic called '{OTHER}' was moved into the '{OTHER}' list")

    missing = [n for n in dict.fromkeys(given) if n not in placed]
    if len(missing) > max(2, len(wanted) // 10):
        problems.append(f"names missing from every topic and from 'other': {_listed(missing)}")
    elif missing:
        other.extend(missing)
        notes.append(f"forgotten by the LLM, put in 'other': {_listed(missing)}")
    if invented:
        notes.append(f"not in the list, dropped: {_listed(sorted(set(invented)))}")
    if twice:
        notes.append(f"placed twice, first place kept: {_listed(sorted(set(twice)))}")

    if max_topics is not None and not min_topics <= len(topics) <= max_topics:
        problems.append(
            f"topics: there must be {min_topics} to {max_topics} topics with names, "
            f"got {len(topics)}"
        )
    if problems:
        raise ExtractionFormatError(problems)
    return Grouping(topics, other, notes)


# --- 4. the saved mapping ------------------------------------------------------------


@dataclass(frozen=True)
class TopicMap:
    """A product's standard topics and the free-form names each one covers."""

    product: str
    topics: dict[str, list[str]]
    other: list[str]
    model: str
    prompt_version: str
    created_at: str
    updated_at: str

    def known(self) -> set[str]:
        return {*self.other, *(m for members in self.topics.values() for m in members)}

    def lookup(self, name: str) -> str | None:
        """The standard topic for a free-form name, `OTHER`, or None if it is not mapped yet."""
        name = norm(name)
        for topic, members in self.topics.items():
            if name in members:
                return topic
        return OTHER if name in self.other else None

    def to_record(self) -> dict[str, Any]:
        return {
            "schema": TOPICS_SCHEMA_VERSION,
            "product": self.product,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "topics": [{"name": t, "members": m} for t, m in self.topics.items()],
            "other": self.other,
        }


def topic_map_from_record(record: dict[str, Any]) -> TopicMap:
    """Read a saved mapping. Raises `ValueError` if it is broken."""
    try:
        topics: dict[str, list[str]] = {}
        for item in record["topics"]:
            name = norm(str(item["name"]))
            if not name or name == OTHER or name in topics:
                raise ValueError(f"bad or repeated topic name {item['name']!r}")
            topics[name] = [norm(str(m)) for m in item["members"]]
        other = [norm(str(m)) for m in record.get("other", [])]
        result = TopicMap(
            product=str(record["product"]),
            topics=topics,
            other=other,
            model=str(record.get("model", "")),
            prompt_version=str(record.get("prompt_version", "")),
            created_at=str(record["created_at"]),
            updated_at=str(record.get("updated_at", record["created_at"])),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"missing or wrong field ({type(exc).__name__}: {exc})") from None
    every = [*other, *(m for members in topics.values() for m in members)]
    twice = sorted({m for m in every if every.count(m) > 1})
    if twice or "" in every:
        raise ValueError(f"each name must appear once and not be empty; check {_listed(twice)}")
    return result


class TopicReader(Protocol):
    def load_topic_map(self, product: str) -> dict[str, Any] | None: ...


def load_topic_map(store: TopicReader, product: str) -> TopicMap | None:
    """The saved mapping, or None if there is none yet."""
    record = store.load_topic_map(product)
    return None if record is None else topic_map_from_record(record)


def move_names(
    topic_map: TopicMap, moves: Iterable[Sequence[str]], now: datetime
) -> tuple[TopicMap, list[str]]:
    """Put free-form names under another standard topic (or "other"), as (name, topic) pairs.
    Returns the new mapping and what changed. Raises `ValueError` if a name or topic does not
    exist, and then nothing is changed. A topic that loses its last name is removed."""
    groups = {**{t: list(ms) for t, ms in topic_map.topics.items()}, OTHER: [*topic_map.other]}
    notes: list[str] = []
    for raw_name, raw_target in moves:
        name, target = norm(raw_name), norm(raw_target)
        source = next((t for t, members in groups.items() if name in members), None)
        if source is None:
            raise ValueError(f"{name!r} is not a known topic name of this product")
        if target not in groups:
            raise ValueError(f"no standard topic {target!r}; choose from: {', '.join(groups)}")
        if source == target:
            notes.append(f"{name!r} is already under {target!r}")
            continue
        groups[source].remove(name)
        groups[target].append(name)
        notes.append(f"{name!r} moved from {source!r} to {target!r}")
    other = groups.pop(OTHER)
    notes += [f"topic {t!r} has no names left, so it is gone" for t, ms in groups.items() if not ms]
    kept = {t: ms for t, ms in groups.items() if ms}
    return replace(topic_map, topics=kept, other=other, updated_at=now.isoformat()), notes


# --- one provider ----------------------------------------------------------------------


@dataclass(frozen=True)
class GroupOutcome:
    grouping: Grouping
    replies: tuple[LLMReply, ...]

    @property
    def model(self) -> str:
        last = self.replies[-1]
        return f"{last.provider}:{last.model}"


class TopicGrouper:
    """Groups topic names with one provider (prompt t1)."""

    def __init__(
        self,
        client: LLMClient,
        *,
        pacer: Pacer | None = None,
        timer: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
        max_format_retries: int = MAX_FORMAT_RETRIES,
        prompt_version: str = prompts.TOPIC_PROMPT_VERSION,
    ) -> None:
        self._client = client
        self._pacer = pacer or Pacer(client.min_interval_s, timer=timer, sleep=sleep)
        self._sleep = sleep
        self._jitter = jitter
        self._max_format_retries = max_format_retries
        self._schema = topic_grouping_json_schema()
        self._system = prompts.build_topic_system_prompt(self._schema, prompt_version)

    def group(
        self,
        product: str,
        names: Sequence[tuple[str, int]],
        *,
        existing: TopicMap | None = None,
    ) -> GroupOutcome:
        """Group `names` (most used first) from scratch, or, given `existing`, fit them into
        its topics."""
        plain = [name for name, _ in names]
        if existing is None:
            low, high = topic_range(len(plain))
            user = prompts.build_topic_user_prompt(
                names, product=product, min_topics=low, max_topics=high
            )

            def parse(text: str) -> Grouping:
                answer = parse_json_form(TopicGrouping, text)
                return check_grouping(answer, plain, min_topics=low, max_topics=high)
        else:
            user = prompts.build_topic_update_prompt(
                names, list(existing.topics.items()), product=product
            )

            def parse(text: str) -> Grouping:
                answer = parse_json_form(TopicGrouping, text)
                return check_grouping(answer, plain, allowed_topics=list(existing.topics))

        grouping, replies = ask_until_valid(
            self._client,
            self._system,
            self._schema,
            user,
            parse,
            source_id=f"topics {product}",
            pacer=self._pacer,
            sleep=self._sleep,
            jitter=self._jitter,
            max_format_retries=self._max_format_retries,
        )
        return GroupOutcome(grouping, replies)


# --- one run ---------------------------------------------------------------------------


class NoTopicNamesError(ValueError):
    """The product has no labelled videos or comments yet, so there is nothing to merge."""


@dataclass(frozen=True)
class TopicResult:
    product: str
    topic_map: TopicMap
    counts: Counter[str]  # times each free-form name was used, right now
    new_names: int  # names the saved mapping did not know (all of them when fresh)
    model: str  # "" when nothing was sent to the LLM
    notes: list[str]

    def topic_counts(self) -> dict[str, int]:
        """Times each standard topic (and "other") was used."""
        totals = {t: sum(self.counts[m] for m in ms) for t, ms in self.topic_map.topics.items()}
        totals[OTHER] = sum(self.counts[m] for m in self.topic_map.other)
        return totals


class TopicStore(TopicReader, Protocol):
    """The part of `db.store.Store` that merging topics uses."""

    def load_extractions(self, product: str) -> list[dict[str, Any]]: ...

    def save_topic_map(self, record: dict[str, Any]) -> None: ...


class TopicMerger:
    def __init__(
        self,
        groupers: Sequence[tuple[str, TopicGrouper]],
        *,
        store: TopicStore,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._failover = Failover(groupers)
        self._store = store
        self._clock = clock

    def run(self, product: str, *, fresh: bool = False) -> TopicResult:
        """Group the product's topic names and save the mapping. Raises `NoTopicNamesError`
        or an `LLMError` (nothing could be grouped)."""
        counts = collect_names(self._store.load_extractions(product))
        if not counts:
            raise NoTopicNamesError(f"no labelled topics found for {product!r}")
        existing = None if fresh else load_topic_map(self._store, product)
        known = existing.known() if existing is not None else set()
        new = [(n, c) for n, c in counts.most_common() if n not in known]
        if existing is not None and not new:
            return TopicResult(product, existing, counts, 0, "", [])

        outcome = self._failover.call(
            f"topics {product}",
            lambda grouper: grouper.group(product, new, existing=existing),
        )
        grouping, now = outcome.grouping, self._clock().isoformat()
        notes = list(grouping.notes)
        if existing is None:
            topic_map = TopicMap(
                product, grouping.topics, grouping.other, outcome.model,
                prompts.TOPIC_PROMPT_VERSION, now, now,
            )
        else:
            topics = {t: [*ms, *grouping.topics.get(t, [])] for t, ms in existing.topics.items()}
            topic_map = TopicMap(
                product, topics, [*existing.other, *grouping.other], outcome.model,
                prompts.TOPIC_PROMPT_VERSION, existing.created_at, now,
            )
            if len(new) > len(known):
                notes.append(
                    f"{len(new)} new names against {len(known)} known ones: if the topics no "
                    "longer fit, run again with --fresh"
                )
        self._store.save_topic_map(topic_map.to_record())
        return TopicResult(product, topic_map, counts, len(new), outcome.model, notes)


def default_topic_merger(settings: Settings, store: TopicStore) -> TopicMerger:
    groupers = [
        (choice.provider, TopicGrouper(make_client(choice, settings)))
        for choice in available_providers(settings, TOPIC_PROVIDERS)
    ]
    return TopicMerger(groupers, store=store)
