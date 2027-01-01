import csv
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from launch_radar.config import Settings
from launch_radar.db import DatabaseError
from launch_radar.goldset import VIDEO_LABEL_COLUMNS
from launch_radar.topics import load_topic_map
from launch_radar.videoscore import (
    ASPECT_COLUMNS,
    AIAspect,
    AIVideo,
    GoldAspect,
    GoldVideo,
    UsageError,
    load_ai,
    load_gold,
    main,
    opinions,
    read_draft,
    render_mistakes,
    render_report,
    save,
    score_all,
    score_video,
    summarise,
    top_topics,
)
from memory_store import MemoryStore

PHONE = "Phone X"
NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
QUOTE = "the battery easily lasts a full day of heavy use"


def add_topics(store: MemoryStore) -> None:
    store.save_topic_map({
        "product": PHONE, "created_at": "2026-12-30T00:00:00Z",
        "topics": [{"name": "battery", "members": ["battery", "battery life"]},
                   {"name": "camera", "members": ["camera", "selfie camera"]},
                   {"name": "price", "members": ["price"]}],
        "other": ["overall"],
    })


def aspect(name: str, sentiment: str, evidence: str = QUOTE) -> dict[str, str]:
    return {"name": name, "sentiment": sentiment, "evidence": evidence}


def draft_entry(n: int, labelled_by: str = "claude, checked by human",
                aspects: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "n": n, "product": PHONE, "overall": "positive", "labelled_by": labelled_by,
        "aspects": aspects if aspects is not None else [
            {"words": "battery life", "topic": "battery", "sentiment": "positive"},
            {"words": "camera", "topic": "Camera ", "sentiment": "positive"},
            {"words": "no telephoto", "topic": "camera", "sentiment": "negative"},
            {"words": "box contents", "topic": "other", "sentiment": "neutral"},
        ],
    }


def gold_video(video_id: str = "v1", language: str = "en") -> GoldVideo:
    return GoldVideo(video_id, PHONE, language, "positive")


def gold_aspect(topic: str, sentiment: str, words: str = "w", video_id: str = "v1") -> GoldAspect:
    return GoldAspect(video_id, PHONE, words, topic, sentiment)


def ai_video(*pairs: tuple[str, str], overall: str = "positive") -> AIVideo:
    return AIVideo("v1", overall, "v2",
                   [AIAspect(f"{t} name", t, s, f"quote about {t}") for t, s in pairs])


# --- the answer key -------------------------------------------------------------------


def test_top_topics_counts_features_skips_other_and_breaks_ties_by_order() -> None:
    aspects = [gold_aspect("camera", "positive"), gold_aspect("other", "neutral"),
               gold_aspect("other", "neutral"), gold_aspect("battery", "positive"),
               gold_aspect("battery", "negative")]
    assert top_topics(aspects) == ["battery", "camera", ""]


def test_read_draft_checks_every_field() -> None:
    store = MemoryStore()
    store.add_video(PHONE, "v1", [])
    store.add_comments(PHONE, "v2", [])  # its comments alone do not give a language
    draft = {"videos": {
        "v1": draft_entry(1),
        "v2": draft_entry(2, labelled_by="claude, awaiting human check", aspects=[
            {"words": "x" * 81, "topic": "", "sentiment": "great"},
        ]),
    }}
    videos, aspects, problems = read_draft(draft, store)
    assert [v.language for v in videos] == ["en", ""]
    assert aspects[1].topic == "camera"  # tidied
    assert problems == [
        "video 2 (v2): not checked by a person yet (labelled_by)",
        "video 2 (v2): no extraction to read the language from",
        "video 2 (v2) feature 1: wording empty or over 80 characters",
        f"video 2 (v2) feature 1 ({'x' * 81}): no topic",
        f"video 2 (v2) feature 1 ({'x' * 81}): 'great' is not a label",
    ]
    assert read_draft({"videos": {}}, store)[2] == ["the draft has no videos"]


def test_save_writes_ids_and_our_words_only(tmp_path: Path) -> None:
    store, labels = MemoryStore(), tmp_path / "labels"
    store.add_video(PHONE, "v1", [aspect("battery", "positive")], language="hi")
    draft = tmp_path / "draft.json"
    draft.write_text(json.dumps({"videos": {"v1": draft_entry(1)}}), encoding="utf-8")

    result = save(draft, labels, store)

    assert (result.videos, result.aspects, result.problems) == (1, 4, [])
    with (labels / "videos.csv").open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == VIDEO_LABEL_COLUMNS
    assert rows[1] == ["v1", PHONE, "hi", "positive", "camera", "battery", ""]
    aspects_text = (labels / "video_aspects.csv").read_text(encoding="utf-8")
    assert aspects_text.splitlines()[0] == ",".join(ASPECT_COLUMNS)
    assert "v1,Phone X,no telephoto,camera,negative" in aspects_text
    assert QUOTE not in aspects_text  # the extraction's quotes never reach the answer key
    videos, aspects = load_gold(labels)
    assert videos == [GoldVideo("v1", PHONE, "hi", "positive")]
    assert len(aspects) == 4


def test_save_writes_nothing_when_a_video_is_unchecked(tmp_path: Path) -> None:
    store = MemoryStore()
    store.add_video(PHONE, "v1", [])
    draft = tmp_path / "draft.json"
    draft.write_text(json.dumps({"videos": {"v1": draft_entry(1, labelled_by="claude")}}),
                     encoding="utf-8")
    result = save(draft, tmp_path / "labels", store)
    assert result.problems
    assert not (tmp_path / "labels").exists()
    with pytest.raises(UsageError, match="no readable draft"):
        save(tmp_path / "missing.json", tmp_path / "labels", store)


def test_load_gold_needs_both_files(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="videoscore save"):
        load_gold(tmp_path)
    (tmp_path / "videos.csv").write_text("video_id\n", encoding="utf-8")
    with pytest.raises(UsageError, match="lacks the columns"):
        load_gold(tmp_path)


# --- what the LLM said ----------------------------------------------------------------


def test_load_ai_maps_names_through_topics_and_marks_unknown_ones() -> None:
    store = MemoryStore()
    add_topics(store)
    topic_map = load_topic_map(store, PHONE)
    record = {"video_id": "v1", "prompt_version": "v2", "combined": {
        "overall_sentiment": "neutral",
        "aspects": [aspect("Battery Life", "positive"), aspect("overall", "positive"),
                    aspect("haptics", "negative")]}}
    ai = load_ai(record, topic_map)
    assert ai.overall == "neutral"
    assert [(a.name, a.topic) for a in ai.aspects] == [
        ("Battery Life", "battery"), ("overall", "other"), ("haptics", "unmapped")
    ]
    assert load_ai({}, None).aspects == []


# --- scores ---------------------------------------------------------------------------


def test_opinions_drop_other_and_repeats() -> None:
    assert opinions([("camera", "positive"), ("camera", "positive"), ("other", "neutral")]) \
        == {("camera", "positive")}


def test_score_video_splits_misses_into_topic_missed_and_wrong_sentiment() -> None:
    gold = [gold_aspect("battery", "positive"), gold_aspect("camera", "positive"),
            gold_aspect("camera", "neutral"), gold_aspect("price", "negative")]
    ai = ai_video(("battery", "positive"), ("camera", "positive"), ("camera", "negative"),
                  ("other", "positive"))
    s = score_video(gold_video(), gold, ai)
    assert s.found == {("battery", "positive"), ("camera", "positive")}
    assert s.missed == {("camera", "neutral"), ("price", "negative")}
    assert s.wrong_sentiment == {("camera", "neutral")}
    assert s.extra == {("camera", "negative")}
    assert s.gold_topics - s.ai_topics == {"price"}


def test_summarise_counts_recall_precision_and_per_sentiment() -> None:
    gold = [gold_aspect("battery", "positive"), gold_aspect("camera", "neutral"),
            gold_aspect("price", "negative")]
    ai = ai_video(("battery", "positive"), ("camera", "positive"), overall="neutral")
    summary = summarise([score_video(gold_video(), gold, ai)])
    assert (summary.recall.hits, summary.recall.n) == (1, 3)
    assert (summary.precision.hits, summary.precision.n) == (1, 2)
    assert (summary.topic_recall.hits, summary.topic_recall.n) == (2, 3)
    assert (summary.topic_precision.hits, summary.topic_precision.n) == (2, 2)
    assert (summary.overall.hits, summary.overall.n) == (0, 1)
    assert summary.recall_by["negative"].n == 1 and summary.recall_by["negative"].hits == 0
    assert summary.precision_by["positive"].n == 2
    assert (summary.topic_missed, summary.wrong_sentiment) == (1, 1)
    assert summary.f1 == pytest.approx(2 * 0.5 * (1 / 3) / (0.5 + 1 / 3))
    assert summarise([]).recall.text() == "–"


def test_score_all_skips_missing_or_failed_extractions() -> None:
    store = MemoryStore()
    add_topics(store)
    store.add_video(PHONE, "v1", [aspect("battery", "positive")])
    store.add_video(PHONE, "v2", [], status="failed")
    videos = [gold_video("v1"), gold_video("v2"), gold_video("v3")]
    aspects = [gold_aspect("battery", "positive")]

    scores, skipped = score_all(videos, aspects, store)

    assert [s.gold.video_id for s in scores] == ["v1"]
    assert scores[0].found == {("battery", "positive")}
    assert [(v.video_id, why) for v, why in skipped] == [
        ("v2", "extraction status 'failed'"), ("v3", "no extraction saved")
    ]
    store.topic_maps.clear()
    with pytest.raises(UsageError, match="launch-radar topics"):
        score_all(videos, aspects, store)


# --- output ---------------------------------------------------------------------------


def test_report_has_numbers_only_and_mistakes_hold_the_quotes() -> None:
    gold = [gold_aspect("battery", "positive", "all-day battery"),
            gold_aspect("price", "negative", "too expensive"),
            gold_aspect("other", "neutral", "box contents")]
    scores = [
        score_video(gold_video("v1", "en"), gold, ai_video(("battery", "negative"))),
        score_video(gold_video("v2", "hi"), [], ai_video()),
    ]
    report = render_report(scores, [(gold_video("v3"), "no extraction saved")], gold, NOW)

    assert "quote about" not in report and "all-day battery" not in report
    assert "| All | 2 |" in report and "| English | 1 |" in report
    assert "| Hindi | 1 |" in report and f"| {PHONE} | 2 |" in report
    assert "1 answer-key features were `other`" in report
    assert "- v3 (Phone X): no extraction saved" in report

    mistakes = render_mistakes(scores, gold)
    assert "| missed | battery | positive | all-day battery | battery name = negative: " \
           "\"quote about battery\" |" in mistakes
    assert "| extra | battery | negative | positive = all-day battery |" in mistakes
    assert "| missed | price | negative | too expensive | – |" in mistakes
    assert "No misses or extras." in mistakes


# --- command line ---------------------------------------------------------------------


def database(store: MemoryStore) -> dict[str, Any]:
    @contextmanager
    def opened(settings: Settings) -> Iterator[MemoryStore]:
        yield store

    return {"load_settings": Settings, "open_store": opened}


def test_main_save_then_score(tmp_path: Path) -> None:
    store, labels = MemoryStore(), tmp_path / "labels"
    add_topics(store)
    store.add_video(PHONE, "v1", [aspect("battery", "positive"),
                                  aspect("selfie camera", "negative")])
    draft = tmp_path / "draft.json"
    draft.write_text(json.dumps({"videos": {"v1": draft_entry(1)}}), encoding="utf-8")
    lines: list[str] = []
    kwargs: dict[str, Any] = dict(draft=draft, labels_dir=labels, eval_dir=tmp_path / "eval",
                                  **database(store),
                                  clock=lambda: NOW, out=lines.append)

    assert main(["save"], **kwargs) == 0
    assert lines[-1].startswith("Saved 1 videos and 4 features")
    assert main([], **kwargs) == 0
    folder = tmp_path / "eval" / "videoscore-20261230T120000Z"
    assert (folder / "report.md").is_file() and (folder / "mistakes.md").is_file()
    assert any("complaints found 100% (1/1" in line for line in lines)


def test_main_reports_usage_errors(tmp_path: Path) -> None:
    lines: list[str] = []
    store = MemoryStore()
    kwargs: dict[str, Any] = dict(draft=tmp_path / "none.json", labels_dir=tmp_path,
                                  eval_dir=tmp_path / "eval", out=lines.append,
                                  **database(store))
    assert main(["save"], **kwargs) == 2
    assert main([], **kwargs) == 2
    assert lines[-1].startswith("Error: no answer key")

    store.add_video(PHONE, "v1", [])
    draft = tmp_path / "draft.json"
    draft.write_text(json.dumps({"videos": {"v1": draft_entry(1, labelled_by="claude")}}),
                     encoding="utf-8")
    kwargs.update(draft=draft)
    assert main(["save"], **kwargs) == 2
    assert lines[-1] == "Nothing saved: fix the draft and run again."

    (tmp_path / "videos.csv").write_text("video_id,product,language,overall\nv9,Phone X,en,"
                                         "positive\n", encoding="utf-8")
    (tmp_path / "video_aspects.csv").write_text(",".join(ASPECT_COLUMNS) + "\n"
                                                "v9,Phone X,w,battery,positive\n",
                                                encoding="utf-8")
    kwargs.update(labels_dir=tmp_path)
    assert main([], **kwargs) == 2
    assert lines[-1] == "Error: none of the answer-key videos has an extraction to score"


def test_main_without_a_usable_database(tmp_path: Path) -> None:
    @contextmanager
    def down(settings: Settings) -> Iterator[MemoryStore]:
        raise DatabaseError("cannot connect")
        yield

    (tmp_path / "videos.csv").write_text("video_id,product,language,overall\nv1,Phone X,en,"
                                         "positive\n", encoding="utf-8")
    (tmp_path / "video_aspects.csv").write_text(",".join(ASPECT_COLUMNS) + "\n"
                                                "v1,Phone X,w,battery,positive\n",
                                                encoding="utf-8")
    for argv in ([], ["save"]):
        lines: list[str] = []
        code = main(argv, draft=tmp_path / "none.json", labels_dir=tmp_path,
                    eval_dir=tmp_path / "eval", load_settings=Settings,
                    open_store=down, out=lines.append)  # type: ignore[arg-type]
        assert (code, lines) == (2, ["Error: cannot connect"])
