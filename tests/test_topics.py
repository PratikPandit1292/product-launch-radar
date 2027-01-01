import json
from collections import Counter
from datetime import UTC, datetime
from typing import Any

import pytest

from launch_radar.config import Settings
from launch_radar.extraction import ExtractionFormatError, parse_json_form
from launch_radar.llm import (
    AllProvidersDownError,
    ExtractionFailedError,
    LLMReply,
    ProviderExhaustedError,
    Turn,
)
from launch_radar.prompts import TOPIC_PROMPT_VERSION
from launch_radar.topics import (
    OTHER,
    TOPIC_PROVIDERS,
    NoTopicNamesError,
    TopicGrouper,
    TopicGrouping,
    TopicMap,
    TopicMerger,
    check_grouping,
    collect_names,
    default_topic_merger,
    load_topic_map,
    move_names,
    norm,
    topic_map_from_record,
    topic_range,
)
from memory_store import MemoryStore

PRODUCT = "Phone X"
NOW = datetime(2026, 12, 30, 9, 0, tzinfo=UTC)


class FakeLLM:
    """Sends the scripted answers in order (a dict is sent as JSON, an exception raised)."""

    def __init__(self, name: str, *script: dict[str, Any] | str | Exception) -> None:
        self.name = name
        self.script = list(script)
        self.calls: list[list[Turn]] = []

    @property
    def provider(self) -> str:
        return self.name

    @property
    def model(self) -> str:
        return f"{self.name}-model"

    @property
    def min_interval_s(self) -> float:
        return 0.0

    def complete(self, system: str, turns: list[Turn], schema: dict[str, Any]) -> LLMReply:
        self.calls.append(list(turns))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        text = item if isinstance(item, str) else json.dumps(item)
        return LLMReply(text, self.name, self.model, 100, 50, 0.2)


def grouper(client: FakeLLM) -> tuple[str, TopicGrouper]:
    return client.name, TopicGrouper(client, sleep=lambda s: None, jitter=lambda: 0.0)


def answer(topics: dict[str, list[str]], other: list[str] | None = None) -> dict[str, Any]:
    return {
        "topics": [{"name": t, "members": m} for t, m in topics.items()],
        "other": other or [],
    }


def grouping(topics: dict[str, list[str]], other: list[str] | None = None) -> TopicGrouping:
    return TopicGrouping.model_validate(answer(topics, other))


# --- counting the names --------------------------------------------------------------


def add_video(store: MemoryStore, video_id: str, names: list[str], status: str = "ok",
              product: str = PRODUCT) -> None:
    store.add_video(product, video_id, [{"name": n, "sentiment": "positive"} for n in names],
                    status=status)


def add_comments(store: MemoryStore, video_id: str, rows: list[tuple[str, list[str]]]) -> None:
    store.add_comments(PRODUCT, video_id, [
        {"status": status, "aspects": [{"name": n, "sentiment": "neutral"} for n in names]}
        for status, names in rows
    ])


def test_collect_names_counts_videos_and_comments() -> None:
    store = MemoryStore()
    add_video(store, "v1", ["Camera", "battery  life"])
    add_video(store, "v2", ["camera"], status="partial")
    add_video(store, "v3", ["price"], status="failed")  # left out
    add_comments(store, "v1", [("ok", ["camera", "price"]), ("failed", ["design"])])

    counts = collect_names(store.load_extractions(PRODUCT))

    assert counts == Counter({"camera": 3, "battery life": 1, "price": 1})
    assert collect_names([]) == Counter()


def test_topic_range_asks_6_to_10_unless_there_are_few_names() -> None:
    assert topic_range(73) == (6, 10)
    assert topic_range(10) == (6, 10)
    assert topic_range(9) == (1, 9)
    assert topic_range(1) == (1, 1)


def test_norm_lowercases_and_collapses_spaces() -> None:
    assert norm("  Fuel   Efficiency ") == "fuel efficiency"


# --- the form and the checks -----------------------------------------------------------


def test_form_rejects_unknown_fields_and_long_names() -> None:
    with pytest.raises(ExtractionFormatError, match="at most 40 characters"):
        parse_json_form(TopicGrouping, json.dumps(answer({"x" * 41: ["x"]})))
    with pytest.raises(ExtractionFormatError, match="extra"):
        parse_json_form(TopicGrouping, '{"topics": [], "notes": "hi"}')
    parsed = parse_json_form(TopicGrouping, '```json\n{"topics": [{"name": " Price ", '
                                            '"members": ["cost"]}]}\n```')
    assert parsed.topics[0].name == "price"
    assert parsed.other == []


def test_check_grouping_accepts_a_clean_answer() -> None:
    names = ["mileage", "fuel efficiency", "looks", "car"]
    result = check_grouping(
        grouping({"mileage": ["mileage", "Fuel Efficiency"], "design": ["looks"]}, ["car"]),
        names, min_topics=1, max_topics=4,
    )
    assert result.topics == {"mileage": ["mileage", "fuel efficiency"], "design": ["looks"]}
    assert result.other == ["car"]
    assert result.notes == []


def test_check_grouping_fixes_small_slips_and_notes_them() -> None:
    names = [f"n{i}" for i in range(30)]
    reply = grouping(
        {"a": [*names[:14], "made up"], "b": [*names[14:28], "n0"], "empty": ["ghost"]}
    )
    result = check_grouping(reply, names, min_topics=1, max_topics=3)
    assert result.topics == {"a": names[:14], "b": names[14:28]}
    assert result.other == ["n28", "n29"]  # forgotten, moved to "other"
    notes = " | ".join(result.notes)
    assert "topic 'empty' had no usable names" in notes
    assert "forgotten by the LLM, put in 'other': 'n28', 'n29'" in notes
    assert "not in the list, dropped: 'ghost', 'made up'" in notes
    assert "placed twice, first place kept: 'n0'" in notes


def test_a_topic_called_other_joins_the_other_list() -> None:
    result = check_grouping(
        grouping({"price": ["price"], "Other": ["car"]}, ["overall"]),
        ["price", "car", "overall"], min_topics=1, max_topics=3,
    )
    assert (result.topics, result.other) == ({"price": ["price"]}, ["overall", "car"])
    assert result.notes == ["a topic called 'other' was moved into the 'other' list"]


def test_check_grouping_sends_real_problems_back() -> None:
    names = [f"n{i}" for i in range(20)]
    with pytest.raises(ExtractionFormatError) as caught:
        check_grouping(
            grouping({"a": names[:5], "A": names[5:10]}), names, min_topics=6, max_topics=10
        )
    problems = caught.value.problems
    assert any("repeated: 'a'" in p for p in problems)
    assert any("names missing" in p and "'n10'" in p for p in problems)
    assert any("6 to 10 topics with names, got 1" in p for p in problems)


def test_check_grouping_with_existing_topics_only_allows_them() -> None:
    with pytest.raises(ExtractionFormatError, match="'tyres' not an existing topic"):
        check_grouping(grouping({"tyres": ["tires"]}), ["tires"], allowed_topics=["price"])
    result = check_grouping(grouping({}, ["tires"]), ["tires"], allowed_topics=["price"])
    assert (result.topics, result.other) == ({}, ["tires"])


def test_long_lists_are_shortened_in_problems() -> None:
    names = [f"n{i:02d}" for i in range(40)]
    with pytest.raises(ExtractionFormatError) as caught:
        check_grouping(grouping({}), names, allowed_topics=[])
    assert caught.value.problems[0].endswith("and 10 more")


# --- the saved mapping -------------------------------------------------------------------


def a_map(**changes: Any) -> TopicMap:
    values: dict[str, Any] = {
        "product": "Phone X",
        "topics": {"camera": ["camera", "photos"], "price": ["price"]},
        "other": ["overall"],
        "model": "gemini:m",
        "prompt_version": "t1",
        "created_at": "2026-12-30T09:00:00+00:00",
        "updated_at": "2026-12-30T09:00:00+00:00",
    }
    return TopicMap(**{**values, **changes})


def test_map_lookup_and_round_trip() -> None:
    topic_map = a_map()
    assert topic_map.lookup("Photos") == "camera"
    assert topic_map.lookup("overall") == OTHER
    assert topic_map.lookup("sunroof") is None
    assert topic_map.known() == {"camera", "photos", "price", "overall"}
    assert topic_map_from_record(topic_map.to_record()) == topic_map


@pytest.mark.parametrize(
    "change",
    [
        {"topics": [{"name": "other", "members": ["x"]}]},
        {"topics": [{"name": "a", "members": ["x"]}, {"name": "A", "members": ["y"]}]},
        {"topics": [{"name": "a", "members": ["x"]}], "other": ["x"]},
        {"topics": [{"name": "a", "members": [""]}]},
        {"topics": [{"name": "a"}]},
        {"created_at": None, "topics": "nope"},
    ],
)
def test_broken_mappings_are_rejected(change: dict[str, Any]) -> None:
    record = {**a_map().to_record(), **change}
    with pytest.raises(ValueError):
        topic_map_from_record(record)


def test_load_topic_map() -> None:
    store = MemoryStore()
    assert load_topic_map(store, PRODUCT) is None
    store.save_topic_map(a_map().to_record())
    assert load_topic_map(store, PRODUCT) == a_map()


# --- moving a name ---------------------------------------------------------------------------

LATER = datetime(2026, 12, 31, 9, 0, tzinfo=UTC)


def test_move_names_between_topics_and_other() -> None:
    before = a_map()
    moved, notes = move_names(
        before, [(" Photos ", "Other"), ("overall", "camera"), ("price", "price")], LATER
    )
    assert moved.topics == {"camera": ["camera", "overall"], "price": ["price"]}
    assert moved.other == ["photos"]
    assert (moved.created_at, moved.updated_at) == (before.created_at, LATER.isoformat())
    assert notes == ["'photos' moved from 'camera' to 'other'",
                     "'overall' moved from 'other' to 'camera'",
                     "'price' is already under 'price'"]
    assert before == a_map()  # the old mapping is left alone


def test_a_topic_that_loses_its_last_name_is_removed() -> None:
    moved, notes = move_names(a_map(), [("price", "camera")], LATER)
    assert moved.topics == {"camera": ["camera", "photos", "price"]}
    assert notes[-1] == "topic 'price' has no names left, so it is gone"
    assert topic_map_from_record(moved.to_record()) == moved


@pytest.mark.parametrize(
    ("move", "message"),
    [
        (("sunroof", "camera"), "'sunroof' is not a known topic name"),
        (("photos", "sunroof"), "no standard topic 'sunroof'; choose from: camera, price, other"),
    ],
)
def test_move_names_refuses_what_does_not_exist(move: tuple[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        move_names(a_map(), [("overall", "price"), move], LATER)


# --- the grouper and the merger ------------------------------------------------------------


def merger(store: MemoryStore, *clients: FakeLLM) -> TopicMerger:
    return TopicMerger([grouper(c) for c in clients], store=store, clock=lambda: NOW)


@pytest.fixture
def store() -> MemoryStore:
    """A small product: 4 names, no mapping yet."""
    s = MemoryStore()
    add_video(s, "v1", ["camera", "photos", "price"])
    add_comments(s, "v1", [("ok", ["camera", "overall"]), ("ok", ["camera"])])
    return s


def test_first_run_groups_everything_and_saves_the_map(store: MemoryStore) -> None:
    llm = FakeLLM("gemini", answer({"camera": ["camera", "photos"], "price": ["price"]},
                                   ["overall"]))

    result = merger(store, llm).run("Phone X")

    sent = llm.calls[0][0].text
    assert "Make between 1 and 4 standard topics." in sent
    assert sent.index("- camera (3)") < sent.index("- photos (1)")  # most used first
    assert result.new_names == 4
    assert result.model == "gemini:gemini-model"
    assert result.topic_counts() == {"camera": 4, "price": 1, OTHER: 1}
    saved = store.topic_maps[PRODUCT]
    assert saved["prompt_version"] == TOPIC_PROMPT_VERSION
    assert saved["topics"][0] == {"name": "camera", "members": ["camera", "photos"]}
    assert saved["created_at"] == saved["updated_at"] == NOW.isoformat()


def test_nothing_new_means_no_llm_call(store: MemoryStore) -> None:
    saved = a_map(topics={"camera": ["camera", "photos"], "price": ["price"]})
    store.save_topic_map(saved.to_record())
    llm = FakeLLM("gemini")

    result = merger(store, llm).run("Phone X")

    assert llm.calls == []
    assert (result.new_names, result.model, result.topic_map) == (0, "", saved)


def test_new_names_join_the_existing_topics(store: MemoryStore) -> None:
    add_comments(store, "v2", [("ok", ["selfie camera", "box contents"])])
    store.save_topic_map(a_map().to_record())
    llm = FakeLLM(
        "gemini",
        answer({"selfies": ["selfie camera"]}),  # not an existing topic: asked again
        answer({"camera": ["selfie camera"]}, ["box contents"]),
    )

    result = merger(store, llm).run("Phone X")

    first = llm.calls[0][0].text
    assert "- camera (includes: camera, photos)" in first
    assert "- selfie camera (1)" in first and "- photos" not in first.split("<names>")[1]
    assert "not an existing topic" in llm.calls[1][-1].text
    assert result.new_names == 2
    assert result.topic_map.topics["camera"] == ["camera", "photos", "selfie camera"]
    assert result.topic_map.other == ["overall", "box contents"]
    assert result.topic_map.created_at == a_map().created_at
    assert result.topic_map.updated_at == NOW.isoformat()
    assert load_topic_map(store, PRODUCT) == result.topic_map
    assert result.notes == []


def test_many_new_names_suggest_a_fresh_run(store: MemoryStore) -> None:
    store.save_topic_map(a_map(topics={"camera": ["camera"]}, other=[]).to_record())
    llm = FakeLLM("gemini", answer({"camera": ["photos"]}, ["price", "overall"]))
    result = merger(store, llm).run("Phone X")
    assert "run again with --fresh" in result.notes[-1]


def test_fresh_ignores_the_saved_map(store: MemoryStore) -> None:
    store.save_topic_map(a_map().to_record())
    llm = FakeLLM("gemini", answer({"camera": ["camera", "photos", "price"]}, ["overall"]))
    result = merger(store, llm).run("Phone X", fresh=True)
    assert result.new_names == 4
    assert load_topic_map(store, PRODUCT) == result.topic_map


def test_no_names_is_an_error() -> None:
    with pytest.raises(NoTopicNamesError):
        merger(MemoryStore(), FakeLLM("gemini")).run("Phone X")


def test_backup_takes_over_when_main_is_used_up(store: MemoryStore) -> None:
    main = FakeLLM("gemini", ProviderExhaustedError("gemini: used up"))
    backup = FakeLLM("groq", answer({"camera": ["camera", "photos"]}, ["price", "overall"]))
    result = merger(store, main, backup).run("Phone X")
    assert result.model == "groq:groq-model"


def test_errors_when_no_answer_can_be_used(store: MemoryStore) -> None:
    with pytest.raises(AllProvidersDownError):
        merger(store, FakeLLM("gemini", ProviderExhaustedError("used up"))).run("Phone X")
    bad = FakeLLM("gemini", *["not json"] * 4)
    with pytest.raises(ExtractionFailedError):
        merger(store, bad).run("Phone X")
    assert store.topic_maps == {}


def test_default_merger_uses_only_providers_with_keys() -> None:
    assert [c.provider for c in TOPIC_PROVIDERS] == ["gemini", "groq"]
    assert TOPIC_PROVIDERS[0].thinking_level == "high"
    assert TOPIC_PROVIDERS[1].reasoning_effort == "low"
    merger_ = default_topic_merger(Settings(groq_api_key="test-key"), MemoryStore())
    assert [name for name, _ in merger_._failover._workers] == ["groq"]
    with pytest.raises(ValueError):
        default_topic_merger(Settings(), MemoryStore())
