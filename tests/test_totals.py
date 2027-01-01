import json
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import Engine, select

from launch_radar.db.models import AspectScore
from launch_radar.db.store import Store
from launch_radar.topics import TopicMap
from launch_radar.totals import (
    FEW,
    UNMAPPED,
    Item,
    NothingToCountError,
    Split,
    Totals,
    TotalsStore,
    build_totals,
    count_rows,
    iso_week,
    load_mentions,
    split,
    to_day,
)
from memory_store import MemoryStore

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
PRODUCT = "Phone X"


def a_topic_map() -> TopicMap:
    return TopicMap(
        product="Phone X",
        topics={"camera": ["camera", "camera low light", "photos"], "battery": ["battery"]},
        other=["overall"],
        model="gemini:m",
        prompt_version="t1",
        created_at="2026-12-30T09:00:00+00:00",
        updated_at="2026-12-30T10:00:00+00:00",
    )


def opinions(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"name": n, "sentiment": s} for n, s in pairs]


def comment(cid: str, sentiment: str, aspects: list[dict[str, str]], *, language: str = "en",
            day: str = "2026-10-14", status: str = "ok",
            red_flag: str | None = None) -> dict[str, Any]:
    return {"comment_id": cid, "text": "never counted", "language": language,
            "published_at": f"{day}T10:00:00Z", "status": status, "sentiment": sentiment,
            "aspects": aspects, "red_flag": red_flag}


@pytest.fixture
def store() -> MemoryStore:
    """Two analysed videos (v2 is sponsored), a failed one, and comments."""
    s = MemoryStore()
    first, second = "2026-10-12T08:00:00Z", "2026-10-20T08:00:00Z"
    s.add_video(PRODUCT, "v1",
                opinions(("camera", "positive"), ("camera low light", "negative"),
                         ("photos", "positive"), ("battery", "neutral")),
                red_flags=[{"type": "defect"}], published_at=first)
    s.add_video(PRODUCT, "v2", opinions(("camera", "negative")), overall="negative",
                language="hi", published_at=second, sponsor_group="sponsored")
    s.add_video(PRODUCT, "v3", opinions(("camera", "positive")), status="failed")
    s.add_comments(PRODUCT, "v1", [
        comment("c1", "negative", opinions(("camera", "negative"), ("photos", "negative"))),
        comment("c2", "positive", opinions(("battery", "positive")), language="hinglish",
                day="2026-10-21"),
        comment("c3", "neutral", [], language="hi", red_flag="safety"),
        comment("c4", "negative", opinions(("camera", "negative")), status="failed"),
    ])
    s.add_comments(PRODUCT, "v2", [
        comment("c5", "negative", opinions(("sunroof", "negative"), ("overall", "negative"))),
    ], sponsor_group="sponsored")
    return s


def build(store: TotalsStore) -> Totals:
    return build_totals(PRODUCT, store, clock=lambda: NOW)


# --- reading -----------------------------------------------------------------------


def test_to_day_and_iso_week() -> None:
    assert to_day("2026-10-14T23:59:00Z") == "2026-10-14"
    assert to_day(None) is None
    assert to_day("soon") is None
    assert iso_week("2026-10-14") == "2026-W42"
    assert iso_week(None) is None


def test_load_mentions_counts_opinions_not_names(store: MemoryStore) -> None:
    loaded = load_mentions(store.load_extractions(PRODUCT), a_topic_map())

    assert sorted(i.item_id for i in loaded.items) == ["c1", "c2", "c3", "c5", "v1", "v2"]
    got = sorted((m.item.item_id, m.topic, m.sentiment) for m in loaded.mentions)
    assert got == [
        ("c1", "camera", "negative"),  # camera + photos: one opinion
        ("c2", "battery", "positive"),
        ("c5", "other", "negative"),
        ("c5", UNMAPPED, "negative"),
        ("v1", "battery", "neutral"),
        ("v1", "camera", "negative"),  # daylight praised, low light criticised: two
        ("v1", "camera", "positive"),
        ("v2", "camera", "negative"),
    ]
    assert dict(loaded.unmapped) == {"sunroof": 1}


def test_items_get_day_sponsorship_and_red_flags(store: MemoryStore) -> None:
    loaded = load_mentions(store.load_extractions(PRODUCT), a_topic_map())
    items = {i.item_id: i for i in loaded.items}
    assert (items["v1"].day, items["v1"].group, items["v1"].red_flags) == (
        "2026-10-12", "organic", ("defect",))
    assert (items["v2"].source, items["v2"].group, items["v2"].language) == (
        "video", "sponsored", "hi")
    assert (items["c5"].group, items["c5"].day) == ("sponsored", "2026-10-14")  # its video's
    assert items["c3"].red_flags == ("safety",)


def test_an_unknown_video_means_unknown_day_and_group() -> None:
    store = MemoryStore()
    store.add_video(PRODUCT, "v1", [], sponsor_group="unknown")
    store.add_comments(PRODUCT, "v1", [comment("c1", "neutral", [])], sponsor_group="unknown")
    video, talk = load_mentions(store.load_extractions(PRODUCT), a_topic_map()).items
    assert (video.day, video.group) == (None, "unknown")
    assert (talk.day, talk.group) == ("2026-10-14", "unknown")  # its own date


def test_without_a_topic_map_everything_is_unmapped(store: MemoryStore) -> None:
    loaded = load_mentions(store.load_extractions(PRODUCT), None)
    assert {m.topic for m in loaded.mentions} == {UNMAPPED}
    assert loaded.unmapped["camera"] == 3


# --- counting ------------------------------------------------------------------------


def test_split_shares_and_few() -> None:
    part = Split(positive=1, neutral=1, negative=2)
    assert (part.total, part.share("negative"), part.few) == (4, 0.5, True)
    assert Split().share("positive") == 0.0
    assert not Split(positive=FEW).few


def test_count_rows_and_split_filters() -> None:
    a = Item("comment", "c1", "v1", "negative", "hinglish", "2026-10-14", "organic")
    b = Item("comment", "c2", "v1", "positive", "en", "2026-10-14", "organic")
    rows = count_rows([(a, "camera", "negative"), (a, "camera", "negative"),
                       (b, "camera", "positive")], with_aspect=True)
    assert rows == [
        {"date": "2026-10-14", "aspect": "camera", "language": "en", "source": "comment",
         "group": "organic", "positive": 1, "neutral": 0, "negative": 0},
        {"date": "2026-10-14", "aspect": "camera", "language": "hinglish",
         "source": "comment", "group": "organic", "positive": 0, "neutral": 0,
         "negative": 2},
    ]
    assert split(rows, language="hindi") == Split(negative=2)
    assert split(rows, aspect="camera").total == 3
    assert split(rows, date=lambda d: d > "2026-10-20") == Split()
    overall = count_rows([(a, "", "negative")], with_aspect=False)
    assert "aspect" not in overall[0]


# --- one run --------------------------------------------------------------------------


def test_build_totals_saves_numbers_only(store: MemoryStore) -> None:
    store.save_topic_map(a_topic_map().to_record())
    totals = build(store)

    record = totals.record
    assert store.scores[PRODUCT] == (totals.aspect_rows, totals.overall_rows)
    assert "never counted" not in json.dumps(record)
    assert record["based_on"] == {"videos": 2, "comments": 4, "videos_with_comments": 2,
                                  "sponsored_videos": 1, "no_date": 0}
    assert record["topics_updated_at"] == "2026-12-30T10:00:00+00:00"
    assert record["red_flags"] == [{"source": "comment", "type": "safety", "count": 1},
                                   {"source": "video", "type": "defect", "count": 1}]
    assert record["unmapped"] == {"sunroof": 1}
    rows = totals.aspect_rows
    assert split(rows, aspect="camera") == Split(positive=1, negative=3)
    assert split(rows, aspect="camera", source="video") == Split(positive=1, negative=2)
    assert split(rows, aspect="camera", group="sponsored") == Split(negative=1)
    assert split(totals.overall_rows, source="comment") == Split(1, 1, 2)
    assert totals.topics() == ["camera", "battery", "other", UNMAPPED]
    assert totals.notes == [
        '1 topic names have no standard topic yet: run launch-radar topics "Phone X" '
        "to place them"
    ]


def test_build_totals_is_repeatable(store: MemoryStore) -> None:
    store.save_topic_map(a_topic_map().to_record())
    first = build(store).record
    assert build(store).record == first


def test_build_totals_notes_and_errors(store: MemoryStore) -> None:
    assert build(store).notes == ['no topics yet: run launch-radar topics "Phone X" first']
    empty = MemoryStore()
    with pytest.raises(NothingToCountError):
        build(empty)
    assert empty.scores == {}


def test_totals_with_the_real_database(built_db: Engine) -> None:
    store = Store(built_db)
    store.save_run({
        "summary": {"product": PRODUCT, "keywords": [], "started_at": NOW.isoformat()},
        "videos": [{
            "details": {"video_id": "v1", "title": "A look", "description": "#ad for Phone X",
                        "published_at": "2026-10-12T08:00:00Z"},
            "comments": {"video_id": "v1", "status": "ok", "comments": [
                {"comment_id": "c1", "text": "great camera", "like_count": 1,
                 "published_at": "2026-10-14T10:00:00Z"}]},
            "transcript": {"video_id": "v1", "status": "no_captions", "transcript": None},
        }],
    })
    row = comment("c1", "positive", opinions(("camera", "positive")))
    store.save_comment_labels({
        "product": PRODUCT, "video_id": "v1", "prompt_version": "c1",
        "created_at": NOW.isoformat(), "comments": [{**row, "like_count": 1, "copies": 0,
                                                    "model": "gemini:m", "error": ""}],
    })
    store.save_topic_map(a_topic_map().to_record())

    totals = build(store)
    build(store)  # the rows are replaced, not added

    assert totals.aspect_rows == [
        {"date": "2026-10-14", "aspect": "camera", "language": "en", "source": "comment",
         "group": "sponsored", "positive": 1, "neutral": 0, "negative": 0}]
    with built_db.connect() as db:
        saved = db.execute(select(AspectScore.aspect, AspectScore.positive)).all()
    assert sorted(saved, key=str) == [("camera", 1), (None, 1)]
