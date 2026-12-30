import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from launch_radar.topics import TopicMap
from launch_radar.totals import (
    FEW,
    UNMAPPED,
    Item,
    NothingToCountError,
    RunFileInfo,
    Split,
    build_totals,
    count_rows,
    iso_week,
    load_mentions,
    split,
    to_day,
)

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
SLUG = "phone-x"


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


class Data:
    """A tiny product on disk: a run file, two analysed videos and their comments."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.extractions = root / "extractions"
        self.folder = self.extractions / SLUG
        self.folder.mkdir(parents=True)
        self.run_file = root / "runs" / SLUG / "run.json"
        self.run_file.parent.mkdir(parents=True)
        videos = [
            ("v1", "Phone X review", "My honest view", "2026-10-12T08:00:00Z"),
            ("v2", "Phone X camera test", "This video is sponsored by Phone X",
             "2026-10-20T08:00:00Z"),
        ]
        run = {"videos": [{"details": {"video_id": v, "title": t, "description": d,
                                       "published_at": p}} for v, t, d, p in videos]}
        self.run_file.write_text(json.dumps(run), encoding="utf-8")

    def video(self, video_id: str, overall: str, aspects: list[dict[str, str]],
              *, status: str = "ok", language: str = "en",
              red_flags: tuple[str, ...] = ()) -> None:
        record = {
            "video_id": video_id, "language": language, "status": status,
            "run_file": self.run_file.as_posix(),
            "combined": {"overall_sentiment": overall, "aspects": aspects, "claims": [],
                         "red_flags": [{"type": t} for t in red_flags]},
        }
        (self.folder / f"{video_id}.json").write_text(json.dumps(record), encoding="utf-8")

    def comments(self, video_id: str, rows: list[dict[str, Any]]) -> None:
        record = {"video_id": video_id, "run_file": self.run_file.as_posix(), "comments": rows}
        (self.folder / f"{video_id}.comments.json").write_text(
            json.dumps(record), encoding="utf-8"
        )

    def topics_file(self) -> None:
        folder = self.root / "topics"
        folder.mkdir(exist_ok=True)
        (folder / f"{SLUG}.json").write_text(
            json.dumps(a_topic_map().to_record()), encoding="utf-8"
        )

    def build(self) -> Any:
        return build_totals(
            "Phone X",
            extractions_dir=self.extractions,
            topics_dir=self.root / "topics",
            totals_dir=self.root / "totals",
            clock=lambda: NOW,
        )


def comment(cid: str, sentiment: str, aspects: list[dict[str, str]], *, language: str = "en",
            day: str = "2026-10-14", status: str = "ok",
            red_flag: str | None = None) -> dict[str, Any]:
    return {"comment_id": cid, "text": "never counted", "language": language,
            "published_at": f"{day}T10:00:00Z", "status": status, "sentiment": sentiment,
            "aspects": aspects, "red_flag": red_flag}


@pytest.fixture
def data(tmp_path: Path) -> Data:
    d = Data(tmp_path)
    d.video("v1", "positive",
            opinions(("camera", "positive"), ("camera low light", "negative"),
                     ("photos", "positive"), ("battery", "neutral")),
            red_flags=("defect",))
    d.video("v2", "negative", opinions(("camera", "negative")), language="hi")
    d.video("v3", "positive", opinions(("camera", "positive")), status="failed")
    d.comments("v1", [
        comment("c1", "negative", opinions(("camera", "negative"), ("photos", "negative"))),
        comment("c2", "positive", opinions(("battery", "positive")), language="hinglish",
                day="2026-10-21"),
        comment("c3", "neutral", [], language="hi", red_flag="safety"),
        comment("c4", "negative", opinions(("camera", "negative")), status="failed"),
    ])
    d.comments("v2", [comment("c5", "negative", opinions(("sunroof", "negative"),
                                                          ("overall", "negative")))])
    return d


# --- reading -----------------------------------------------------------------------


def test_to_day_and_iso_week() -> None:
    assert to_day("2026-10-14T23:59:00Z") == "2026-10-14"
    assert to_day(None) is None
    assert to_day("soon") is None
    assert iso_week("2026-10-14") == "2026-W42"
    assert iso_week(None) is None


def test_load_mentions_counts_opinions_not_names(data: Data) -> None:
    loaded = load_mentions("Phone X", a_topic_map(), data.extractions)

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
    assert loaded.skipped_files == 0


def test_items_get_day_sponsorship_and_red_flags(data: Data) -> None:
    loaded = load_mentions("Phone X", a_topic_map(), data.extractions)
    items = {i.item_id: i for i in loaded.items}
    assert (items["v1"].day, items["v1"].group, items["v1"].red_flags) == (
        "2026-10-12", "organic", ("defect",))
    assert (items["v2"].source, items["v2"].group, items["v2"].language) == (
        "video", "sponsored", "hi")
    assert (items["c5"].group, items["c5"].day) == ("sponsored", "2026-10-14")  # its video's
    assert items["c3"].red_flags == ("safety",)


def test_missing_run_file_means_unknown_day_and_group(data: Data) -> None:
    data.run_file.unlink()
    items = load_mentions("Phone X", a_topic_map(), data.extractions).items
    video = next(i for i in items if i.item_id == "v1")
    assert (video.day, video.group) == (None, "unknown")
    assert next(i for i in items if i.item_id == "c1").day == "2026-10-14"  # its own date


def test_without_a_topic_map_everything_is_unmapped(data: Data) -> None:
    loaded = load_mentions("Phone X", None, data.extractions)
    assert {m.topic for m in loaded.mentions} == {UNMAPPED}
    assert loaded.unmapped["camera"] == 3


def test_unreadable_files_are_skipped(data: Data) -> None:
    (data.folder / "broken.json").write_text("{", encoding="utf-8")
    data.comments("v9", [{"comment_id": "c9", "status": "ok"}])  # no sentiment
    loaded = load_mentions("Phone X", a_topic_map(), data.extractions)
    assert loaded.skipped_files == 2
    assert "c9" not in {i.item_id for i in loaded.items}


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


def test_build_totals_saves_numbers_only(data: Data) -> None:
    data.topics_file()
    totals = data.build()

    record = json.loads((data.root / "totals" / f"{SLUG}.json").read_text(encoding="utf-8"))
    assert record == totals.record
    assert "never counted" not in json.dumps(record)
    assert record["based_on"] == {"videos": 2, "comments": 4, "videos_with_comments": 2,
                                  "sponsored_videos": 1, "no_date": 0, "files_skipped": 0}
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
        '1 topic names are not in the topics file yet: run launch-radar topics "Phone X" '
        "to place them"
    ]


def test_build_totals_is_repeatable(data: Data) -> None:
    data.topics_file()
    first = data.build().record
    assert data.build().record == first


def test_build_totals_notes_and_errors(data: Data, tmp_path: Path) -> None:
    (data.folder / "broken.json").write_text("{", encoding="utf-8")
    notes = data.build().notes
    assert notes[0] == 'no topics file yet: run launch-radar topics "Phone X" first'
    assert "1 unreadable files were skipped" in notes[1]

    (data.root / "topics").mkdir()
    (data.root / "topics" / f"{SLUG}.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="broken"):
        data.build()

    empty = Data(tmp_path / "empty")
    with pytest.raises(NothingToCountError):
        empty.build()


def test_a_file_without_a_run_file_path_reads_nothing(caplog: pytest.LogCaptureFixture) -> None:
    info = RunFileInfo().get("", "v1")
    assert (info.day, info.group) == (None, "unknown")
    assert caplog.records == []
