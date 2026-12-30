import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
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
    norm,
    topic_map_from_record,
    topic_range,
)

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


def write_video(folder: Path, video_id: str, names: list[str], status: str = "ok") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "status": status,
        "combined": {
            "overall_sentiment": "positive",
            "aspects": [{"name": n, "sentiment": "positive"} for n in names],
        },
    }
    (folder / f"{video_id}.json").write_text(json.dumps(record), encoding="utf-8")


def write_comments(folder: Path, video_id: str, rows: list[tuple[str, list[str]]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "comments": [
            {"status": status, "aspects": [{"name": n, "sentiment": "neutral"} for n in names]}
            for status, names in rows
        ]
    }
    (folder / f"{video_id}.comments.json").write_text(json.dumps(record), encoding="utf-8")


def test_collect_names_counts_videos_and_comments(tmp_path: Path) -> None:
    folder = tmp_path / "phone-x"
    write_video(folder, "v1", ["Camera", "battery  life"])
    write_video(folder, "v2", ["camera"], status="partial")
    write_video(folder, "v3", ["price"], status="failed")  # left out
    write_comments(folder, "v1", [("ok", ["camera", "price"]), ("failed", ["design"])])
    (folder / "broken.json").write_text("{", encoding="utf-8")
    write_video(tmp_path / "other-product", "v9", ["sunroof"])

    counts = collect_names("Phone X", tmp_path)

    assert counts == Counter({"camera": 3, "battery life": 1, "price": 1})
    assert collect_names("Nothing Here", tmp_path) == Counter()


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
def test_broken_hand_edits_are_rejected(change: dict[str, Any]) -> None:
    record = {**a_map().to_record(), **change}
    with pytest.raises(ValueError):
        topic_map_from_record(record)


def test_load_topic_map(tmp_path: Path) -> None:
    path = tmp_path / "phone-x.json"
    assert load_topic_map(path) is None
    path.write_text(json.dumps(a_map().to_record()), encoding="utf-8")
    assert load_topic_map(path) == a_map()
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.*--fresh"):
        load_topic_map(path)


# --- the grouper and the merger ------------------------------------------------------------


def merger(tmp_path: Path, *clients: FakeLLM) -> TopicMerger:
    return TopicMerger(
        [grouper(c) for c in clients],
        extractions_dir=tmp_path / "extractions",
        topics_dir=tmp_path / "topics",
        clock=lambda: NOW,
    )


def small_product(tmp_path: Path) -> None:
    folder = tmp_path / "extractions" / "phone-x"
    write_video(folder, "v1", ["camera", "photos", "price"])
    write_comments(folder, "v1", [("ok", ["camera", "overall"]), ("ok", ["camera"])])


def test_first_run_groups_everything_and_saves_the_map(tmp_path: Path) -> None:
    small_product(tmp_path)
    llm = FakeLLM("gemini", answer({"camera": ["camera", "photos"], "price": ["price"]},
                                   ["overall"]))

    result = merger(tmp_path, llm).run("Phone X")

    sent = llm.calls[0][0].text
    assert "Make between 1 and 4 standard topics." in sent
    assert sent.index("- camera (3)") < sent.index("- photos (1)")  # most used first
    assert result.new_names == 4
    assert result.model == "gemini:gemini-model"
    assert result.topic_counts() == {"camera": 4, "price": 1, OTHER: 1}
    saved = json.loads((tmp_path / "topics" / "phone-x.json").read_text(encoding="utf-8"))
    assert saved["prompt_version"] == TOPIC_PROMPT_VERSION
    assert saved["topics"][0] == {"name": "camera", "members": ["camera", "photos"]}
    assert saved["created_at"] == saved["updated_at"] == NOW.isoformat()


def test_nothing_new_means_no_llm_call(tmp_path: Path) -> None:
    small_product(tmp_path)
    (tmp_path / "topics").mkdir()
    saved = a_map(topics={"camera": ["camera", "photos"], "price": ["price"]})
    (tmp_path / "topics" / "phone-x.json").write_text(
        json.dumps(saved.to_record()), encoding="utf-8"
    )
    llm = FakeLLM("gemini")

    result = merger(tmp_path, llm).run("Phone X")

    assert llm.calls == []
    assert (result.new_names, result.model, result.topic_map) == (0, "", saved)


def test_new_names_join_the_existing_topics(tmp_path: Path) -> None:
    small_product(tmp_path)
    write_comments(tmp_path / "extractions" / "phone-x", "v2",
                   [("ok", ["selfie camera", "box contents"])])
    path = tmp_path / "topics" / "phone-x.json"
    path.parent.mkdir()
    path.write_text(json.dumps(a_map().to_record()), encoding="utf-8")
    llm = FakeLLM(
        "gemini",
        answer({"selfies": ["selfie camera"]}),  # not an existing topic: asked again
        answer({"camera": ["selfie camera"]}, ["box contents"]),
    )

    result = merger(tmp_path, llm).run("Phone X")

    first = llm.calls[0][0].text
    assert "- camera (includes: camera, photos)" in first
    assert "- selfie camera (1)" in first and "- photos" not in first.split("<names>")[1]
    assert "not an existing topic" in llm.calls[1][-1].text
    assert result.new_names == 2
    assert result.topic_map.topics["camera"] == ["camera", "photos", "selfie camera"]
    assert result.topic_map.other == ["overall", "box contents"]
    assert result.topic_map.created_at == a_map().created_at
    assert result.topic_map.updated_at == NOW.isoformat()
    assert load_topic_map(path) == result.topic_map
    assert result.notes == []


def test_many_new_names_suggest_a_fresh_run(tmp_path: Path) -> None:
    small_product(tmp_path)
    path = tmp_path / "topics" / "phone-x.json"
    path.parent.mkdir()
    path.write_text(json.dumps(a_map(topics={"camera": ["camera"]}, other=[]).to_record()),
                    encoding="utf-8")
    llm = FakeLLM("gemini", answer({"camera": ["photos"]}, ["price", "overall"]))
    result = merger(tmp_path, llm).run("Phone X")
    assert "run again with --fresh" in result.notes[-1]


def test_fresh_ignores_the_saved_map(tmp_path: Path) -> None:
    small_product(tmp_path)
    path = tmp_path / "topics" / "phone-x.json"
    path.parent.mkdir()
    path.write_text("{ broken", encoding="utf-8")  # --fresh is the way out of a broken file
    llm = FakeLLM("gemini", answer({"camera": ["camera", "photos", "price"]}, ["overall"]))
    result = merger(tmp_path, llm).run("Phone X", fresh=True)
    assert result.new_names == 4
    assert load_topic_map(path) == result.topic_map
    with pytest.raises(ValueError, match="broken"):
        path.write_text("{ broken", encoding="utf-8")
        merger(tmp_path, FakeLLM("gemini")).run("Phone X")


def test_no_names_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(NoTopicNamesError):
        merger(tmp_path, FakeLLM("gemini")).run("Phone X")


def test_backup_takes_over_when_main_is_used_up(tmp_path: Path) -> None:
    small_product(tmp_path)
    main = FakeLLM("gemini", ProviderExhaustedError("gemini: used up"))
    backup = FakeLLM("groq", answer({"camera": ["camera", "photos"]}, ["price", "overall"]))
    result = merger(tmp_path, main, backup).run("Phone X")
    assert result.model == "groq:groq-model"


def test_errors_when_no_answer_can_be_used(tmp_path: Path) -> None:
    small_product(tmp_path)
    with pytest.raises(AllProvidersDownError):
        merger(tmp_path, FakeLLM("gemini", ProviderExhaustedError("used up"))).run("Phone X")
    bad = FakeLLM("gemini", *["not json"] * 4)
    with pytest.raises(ExtractionFailedError):
        merger(tmp_path, bad).run("Phone X")
    assert not (tmp_path / "topics" / "phone-x.json").exists()


def test_default_merger_uses_only_providers_with_keys() -> None:
    assert [c.provider for c in TOPIC_PROVIDERS] == ["gemini", "groq"]
    assert TOPIC_PROVIDERS[0].thinking_level == "high"
    assert TOPIC_PROVIDERS[1].reasoning_effort == "low"
    merger_ = default_topic_merger(Settings(groq_api_key="test-key"))
    assert [name for name, _ in merger_._failover._workers] == ["groq"]
    with pytest.raises(ValueError):
        default_topic_merger(Settings())
