import _thread
import json
import os
import re
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine

from launch_radar.config import Settings
from launch_radar.db.store import Store
from launch_radar.extraction import ExtractionFormatError, parse_json_form
from launch_radar.llm import LLMReply, LLMRequestError, ProviderExhaustedError, Turn
from launch_radar.parallel import LLM_WORKERS
from launch_radar.prompts import SUMMARY_PROMPT_VERSION
from launch_radar.report import (
    MAX_POINTS,
    REPORT_PROVIDERS,
    Card,
    CardAnswer,
    CardWriter,
    NoTopicsError,
    Point,
    ReportBuilder,
    ReportStore,
    Source,
    build_sample,
    check_points,
    default_report_builder,
    escape,
    fingerprint,
    headline,
    load_cards,
    load_evidence,
    paid_vs_organic,
    purge_old_reports,
    select_comments,
    select_reviewer_quotes,
)
from launch_radar.topics import TopicMap
from launch_radar.totals import NothingToCountError, Totals
from memory_store import MemoryStore

PRODUCT = "Phone X"
NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
SLUG = "phone-x"


def src(item_id: str, sentiment: str = "negative", likes: int = 0, text: str = "",
        kind: str = "comment", video_id: str = "v1") -> Source:
    return Source("comment" if kind == "comment" else "video", item_id, video_id,
                  text or f"text of {item_id}", sentiment, likes)


# --- the evidence ----------------------------------------------------------------------


def a_topic_map() -> TopicMap:
    return TopicMap("Phone X", {"camera": ["camera", "photos"], "battery": ["battery"]},
                    ["overall"], "gemini:m", "t1", "2026-12-30T09:00:00+00:00",
                    "2026-12-30T09:00:00+00:00")


def row(cid: str, sentiment: str, aspects: list[tuple[str, str]], *, likes: int = 0,
        status: str = "ok", red_flag: str | None = None, text: str = "") -> dict[str, Any]:
    return {"comment_id": cid, "text": text or f"comment {cid}", "language": "en",
            "like_count": likes, "published_at": "2026-10-14T10:00:00Z", "status": status,
            "sentiment": sentiment, "red_flag": red_flag,
            "aspects": [{"name": n, "sentiment": s} for n, s in aspects]}


def add_video(store: MemoryStore, video_id: str, aspects: list[tuple[str, str, str]], *,
              status: str = "ok", red_flags: list[dict[str, str]] | None = None) -> None:
    store.add_video(PRODUCT, video_id,
                    [{"name": n, "sentiment": s, "evidence": e} for n, s, e in aspects],
                    status=status, red_flags=red_flags or [])


@pytest.fixture
def store() -> MemoryStore:
    s = MemoryStore()
    s.add_comments(PRODUCT, "v1", [
        row("c1", "negative", [("camera", "negative"), ("photos", "positive")], likes=5),
        row("c2", "positive", [("battery", "positive"), ("overall", "positive")]),
        row("c3", "neutral", [("sunroof", "neutral")]),  # has no standard topic
        row("c4", "negative", [("camera", "negative")], status="failed"),
        row("c5", "negative", [], red_flag="defect", text="it broke"),
    ])
    add_video(s, "v2", [("camera", "positive", "the camera is great"),
                        ("photos", "positive", "the camera is great"),
                        ("battery", "negative", "battery dies by noon")],
              red_flags=[{"type": "safety", "evidence": "it got very hot"}])
    add_video(s, "v3", [("camera", "positive", "ignored")], status="failed")
    return s


@pytest.fixture
def grouped_store(store: MemoryStore) -> MemoryStore:
    """The same product, with its topics saved."""
    store.save_topic_map(a_topic_map().to_record())
    return store


def test_load_evidence_groups_sources_by_topic(store: MemoryStore) -> None:
    evidence = load_evidence(store.load_extractions(PRODUCT), a_topic_map())
    camera = evidence.by_topic["camera"]
    assert [(s.kind, s.item_id, s.sentiment) for s in camera] == [
        ("video", "v2", "positive"),  # the same quote twice in one video: once
        ("comment", "c1", "negative"),  # camera and photos: one source, first feeling
    ]
    assert camera[1].likes == 5
    assert [s.item_id for s in evidence.by_topic["battery"]] == ["v2", "c2"]
    assert set(evidence.by_topic) == {"camera", "battery"}  # no "other", no unknown names
    assert [(f.kind, f.type, f.text) for f in evidence.red_flags] == [
        ("video", "safety", "it got very hot"), ("comment", "defect", "it broke")]


def test_a_comment_without_its_text_is_not_evidence() -> None:
    store = MemoryStore()  # the text was deleted after 30 days, the label was not
    gone = row("c1", "negative", [("camera", "negative")], red_flag="defect") | {"text": ""}
    store.add_comments(PRODUCT, "v1", [gone, row("c2", "positive", [("camera", "positive")])])
    evidence = load_evidence(store.load_extractions(PRODUCT), a_topic_map())
    assert [s.item_id for s in evidence.by_topic["camera"]] == ["c2"]
    assert evidence.red_flags == []
    assert load_evidence([], a_topic_map()).by_topic == {}


def test_links_open_the_comment_or_the_video() -> None:
    assert src("c9", video_id="v1").link() == "https://www.youtube.com/watch?v=v1&lc=c9"
    assert src("v1", kind="video").link() == "https://www.youtube.com/watch?v=v1"


def test_source_record_round_trip() -> None:
    source = src("c1", likes=3)
    assert Source.from_record(source.to_record()) == source
    with pytest.raises(ValueError):
        Source.from_record({**source.to_record(), "kind": "tweet"})


# --- choosing what to send -------------------------------------------------------------


def test_select_comments_keeps_all_when_few_most_liked_first() -> None:
    chosen = select_comments([src("a", likes=1), src("b", likes=9), src("r", kind="video")])
    assert [s.item_id for s in chosen] == ["b", "a"]


def test_select_comments_balances_sentiments() -> None:
    sources = ([src(f"n{i}", "negative", likes=100 - i) for i in range(10)]
               + [src(f"p{i}", "positive", likes=500 - i) for i in range(100)]
               + [src(f"u{i}", "neutral", likes=i) for i in range(40)])
    chosen = select_comments(sources, cap=60, floor=10)
    count = {s: sum(c.sentiment == s for c in chosen) for s in ("negative", "positive",
                                                                "neutral")}
    assert len(chosen) == 60
    assert count["negative"] == 10  # all of the minority view
    assert count["positive"] > count["neutral"] >= 10
    assert chosen == sorted(chosen, key=lambda s: (-s.likes, s.item_id))
    assert "u39" in {c.item_id for c in chosen}  # the most-liked neutral is kept
    assert "u0" not in {c.item_id for c in chosen}


def test_select_reviewer_quotes_spreads_over_videos() -> None:
    sources = [src(f"q{i}", kind="video", video_id=v) for i, v in
               enumerate(["b", "a", "a", "a", "b", "c"])]
    chosen = select_reviewer_quotes(sources, cap=4)
    assert [(s.video_id, s.item_id) for s in chosen] == [("a", "q1"), ("b", "q0"),
                                                         ("c", "q5"), ("a", "q2")]


def test_build_sample_numbers_sources_within_the_budget() -> None:
    sources = [src("c1", likes=3, text="x" * 100), src("c2", likes=2, text="y" * 100),
               src("c3", likes=1, text="z" * 100), src("v1", kind="video", text="w" * 50)]
    sample = build_sample(sources, budget=260)
    assert [(sid, s.item_id) for sid, s in sample] == [("C1", "c1"), ("C2", "c2"),
                                                       ("R1", "v1")]
    tiny = build_sample([src("c1", text="x" * 400)], budget=10)
    assert [sid for sid, _ in tiny] == ["C1"]  # one comment is always sent
    assert build_sample([]) == []


def test_fingerprint_changes_with_what_is_sent() -> None:
    sample = [("C1", src("c1"))]
    assert fingerprint("camera", sample, "s1") == fingerprint("camera", sample, "s1")
    assert fingerprint("camera", sample, "s1") != fingerprint("camera", sample, "s2")
    assert fingerprint("camera", sample, "s1") != fingerprint("battery", sample, "s1")
    changed = [("C1", src("c1", text="edited"))]
    assert fingerprint("camera", sample, "s1") != fingerprint("camera", changed, "s1")


# --- the form and the checks -------------------------------------------------------------


def answer(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "summary": "Owners like the photos but the night shots disappoint.",
        "dislikes": [{"text": "Night shots are blurry.", "sources": ["C1", "c2", "C1"]}],
        "likes": [{"text": "Daylight photos are sharp.", "sources": ["R1"]}],
        "requests": [],
    }
    return {**base, **changes}


SAMPLE = [("C1", src("c1", likes=2)), ("C2", src("c2", likes=7)),
          ("R1", src("v1", "positive", kind="video"))]


def test_check_points_resolves_and_cleans_citations() -> None:
    card = check_points(CardAnswer.model_validate(answer()), SAMPLE)
    assert [s.item_id for s in card.dislikes[0].sources] == ["c1", "c2"]  # case, repeats
    assert card.likes[0].sources[0].kind == "video"
    assert card.notes == ()


def test_check_points_drops_unknown_ids_and_empty_points() -> None:
    reply = answer(dislikes=[{"text": "Real.", "sources": ["[C1]", "C99"]},
                             {"text": "Made up.", "sources": ["C42"]}])
    card = check_points(CardAnswer.model_validate(reply), SAMPLE)
    assert [p.text for p in card.dislikes] == ["Real."]
    assert card.notes == ("dislikes: unknown source IDs dropped: C99",
                          "dislikes: unknown source IDs dropped: C42",
                          "dislikes: a point with no real source was dropped")


@pytest.mark.parametrize("text", ["Many owners complain.", "The majority dislike it.",
                                  "A significant number of buyers wait.",
                                  "Most owners say so.", "A few report heat."])
def test_counting_words_are_sent_back(text: str) -> None:
    with pytest.raises(ExtractionFormatError, match="do not guess how many"):
        check_points(CardAnswer.model_validate(answer(summary=text)), SAMPLE)


def test_superlatives_and_quoted_figures_are_fine() -> None:
    reply = answer(summary="It has the most powerful engine; owners quote 12 km/l.")
    assert check_points(CardAnswer.model_validate(reply), SAMPLE).summary.startswith("It")


def test_form_trims_extra_points_and_rejects_bad_answers() -> None:
    many = [{"text": f"p{i}", "sources": ["C1"]} for i in range(6)]
    parsed = parse_json_form(CardAnswer, json.dumps(answer(likes=many)))
    assert len(parsed.likes) == MAX_POINTS
    with pytest.raises(ExtractionFormatError):
        parse_json_form(CardAnswer, json.dumps(answer(summary="")))
    with pytest.raises(ExtractionFormatError):
        parse_json_form(CardAnswer, json.dumps(
            answer(likes=[{"text": "no sources", "sources": []}])))


def test_point_counts_and_quote_choice() -> None:
    point = Point("Night shots are blurry.", (
        src("c1", "positive", likes=50),  # wrong sentiment: last
        src("c2", "negative", likes=1, text="x" * 300),  # too long to show whole
        src("c3", "negative", likes=2),
        src("v1", "negative", kind="video", video_id="v1"),
        src("v1b", "negative", kind="video", video_id="v1"),
    ))
    assert (point.comments, point.reviewers) == (3, 1)
    assert [s.item_id for s in point.quotes("negative")] == ["c3", "v1"]
    assert [s.item_id for s in point.quotes(None, count=3)] == ["c1", "v1", "c3"]


# --- saved cards --------------------------------------------------------------------------


def a_card(topic: str = "camera", mark: str = "abc") -> Card:
    checked = check_points(CardAnswer.model_validate(answer()), SAMPLE)
    return Card(topic, checked, 2, 5, 1, "gemini:m", "s1", mark, NOW.isoformat())


def test_card_round_trip_and_loading() -> None:
    card, store = a_card(), MemoryStore()
    assert Card.from_record(card.to_record()) == card
    assert load_cards(store, PRODUCT) == {}
    store.save_cards(PRODUCT, [card.to_record()])
    assert load_cards(store, PRODUCT) == {"camera": card}


def test_purge_old_reports(tmp_path: Path) -> None:
    folder = tmp_path / SLUG
    folder.mkdir()
    old, new = folder / "2026-11-01.md", folder / "2026-12-30.md"
    old.write_text("old", encoding="utf-8")
    new.write_text("new", encoding="utf-8")
    stamp = (NOW - timedelta(days=31)).timestamp()
    os.utime(old, (stamp, stamp))
    os.utime(new, (NOW.timestamp(), NOW.timestamp()))
    assert purge_old_reports(folder, NOW) == 1
    assert not old.exists() and new.exists()
    assert purge_old_reports(tmp_path / "none", NOW) == 0


# --- writing the report -------------------------------------------------------------------


def test_escape_makes_one_safe_line() -> None:
    assert escape("a *b*\n[link](x) <script> _c_ | #1") == (
        "a \\*b\\* \\[link\\](x) \\<script\\> \\_c\\_ | #1")
    assert escape("abcdef", limit=3) == "abc…"


def score(aspect: str | None, source: str, pos: int, neu: int, neg: int,
          language: str = "en") -> dict[str, Any]:
    row_: dict[str, Any] = {"date": "2026-10-14"}
    if aspect is not None:
        row_["aspect"] = aspect
    return row_ | {"language": language, "source": source, "group": "organic",
                   "positive": pos, "neutral": neu, "negative": neg}


def test_headline_is_built_from_the_counts() -> None:
    record = {
        "aspect_scores": [score("camera", "comment", 10, 5, 15), score("battery", "comment",
                                                                        20, 5, 0),
                          score("price", "comment", 1, 0, 1), score("other", "comment",
                                                                     90, 0, 0)],
        "overall_scores": [score(None, "comment", 10, 20, 10), score(None, "video", 3, 0, 1)],
    }
    lines = headline(Totals("Phone X", record))
    assert lines == [
        "- Most discussed: camera (30), battery (25), price (2)",
        "- Most criticised (20+ opinions): camera 50% negative, battery 0% negative",
        "- Most praised (20+ opinions): battery 80% positive, camera 33% positive",
        "- Reviewers vs audience: 75% of 4 video reviews are positive, against 25% of 40 "
        "comments",
    ]


def grouped(source: str, group: str, pos: int, neu: int, neg: int) -> dict[str, Any]:
    return score(None, source, pos, neu, neg) | {"group": group}


def test_paid_vs_organic_splits_reviews_and_comments_by_group() -> None:
    record = {
        "based_on": {"sponsored_videos": 2},
        "aspect_scores": [],
        "overall_scores": [
            grouped("video", "sponsored", 2, 0, 0),
            grouped("comment", "sponsored", 10, 5, 5),
            grouped("video", "organic", 15, 3, 2),
            grouped("comment", "organic", 30, 50, 20),
            grouped("comment", "organic", 0, 0, 0),
        ],
    }
    lines = paid_vs_organic(Totals("Phone X", record))
    assert lines[:2] == ["## Paid vs organic reviews", ""]
    assert "2 videos found to be sponsored." in lines[2]
    assert ("| Sponsored | 2: 100% positive · 0% neutral · 0% negative (few) | "
            "20: 50% positive · 25% neutral · 25% negative |") in lines
    assert ("| Organic | 20: 75% positive · 15% neutral · 10% negative | "
            "100: 30% positive · 50% neutral · 20% negative |") in lines
    assert not any(line.startswith("| Unknown") for line in lines)  # empty group left out
    assert any("not disclosed" in line for line in lines)


def test_paid_vs_organic_shows_unknown_and_none() -> None:
    record = {
        "based_on": {"sponsored_videos": 1},
        "aspect_scores": [],
        "overall_scores": [grouped("video", "sponsored", 0, 1, 0),
                           grouped("comment", "unknown", 1, 0, 0)],
    }
    lines = paid_vs_organic(Totals("Phone X", record))
    assert "1 video found to be sponsored." in lines[2]
    assert "| Organic | none | none |" in lines
    assert "| Unknown | none | 1: 100% positive · 0% neutral · 0% negative (few) |" in lines


def test_paid_vs_organic_explains_when_nothing_is_sponsored() -> None:
    record = {"based_on": {"sponsored_videos": 0}, "aspect_scores": [],
              "overall_scores": [grouped("video", "organic", 3, 0, 0)]}
    lines = paid_vs_organic(Totals("Phone X", record))
    assert lines[2].startswith("No video was found to be sponsored")
    assert not any(line.startswith("|") for line in lines)
    assert any("not disclosed" in line for line in lines)


# --- the builder ------------------------------------------------------------------------------


class FakeLLM:
    """Answers with the scripted replies in order (dicts as JSON, exceptions raised); with
    no script left, cites the first source it was sent."""

    def __init__(self, name: str, *script: dict[str, Any] | Exception) -> None:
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
        item = self.script.pop(0) if self.script else None
        if isinstance(item, Exception):
            raise item
        if item is None:
            first = turns[0].text.split("<sources>\n")[1].split(".")[0]
            item = answer(dislikes=[{"text": "A real problem.", "sources": [first]}],
                          likes=[], requests=[])
        return LLMReply(json.dumps(item), self.name, self.model, 100, 50, 0.3)


def builder(store: ReportStore, folder: Path, *clients: FakeLLM,
            lines: list[str] | None = None, workers: int = 1) -> ReportBuilder:
    writers = [(c.name, CardWriter(c, sleep=lambda s: None, jitter=lambda: 0.0))
               for c in clients]
    return ReportBuilder(writers, store=store, reports_dir=folder, clock=lambda: NOW,
                         progress=(lines.append if lines is not None else lambda line: None),
                         workers=workers)


def test_report_writes_cards_and_markdown(grouped_store: MemoryStore, tmp_path: Path) -> None:
    llm = FakeLLM("gemini")
    lines: list[str] = []

    result = builder(grouped_store, tmp_path, llm, lines=lines).run("Phone X")

    assert (result.cards_new, result.cards_reused, result.failed) == (
        ["camera", "battery"], [], {})
    assert lines == ["[1/2] camera: new card (gemini:gemini-model)",
                     "[2/2] battery: new card (gemini:gemini-model)"]
    sent = llm.calls[0][0].text
    assert "Topic: camera" in sent and "C1. comment c1" in sent
    assert "R1. the camera is great" in sent
    report = result.path.read_text(encoding="utf-8")
    assert result.path == tmp_path / SLUG / "2026-12-30.md"
    assert report.startswith("# Phone X: launch reception report")
    assert "## Camera" in report and "## Battery" in report and "## Other" not in report
    assert "**2 opinions** · 50% positive · 0% neutral · 50% negative" in report
    assert "- A real problem. (1 comment)" in report
    assert '"comment c1" ([comment](https://www.youtube.com/watch?v=v1&lc=c1))' in report
    assert "*Based on 1 of 1 comments and 1 reviewer quotes." in report
    assert "1 defect, 1 safety. Examples:" in report
    assert report.index("- safety:") < report.index("- defect:")  # safety first
    saved = grouped_store.cards[PRODUCT]
    assert [c["topic"] for c in saved] == ["camera", "battery"]
    assert saved[0]["prompt_version"] == SUMMARY_PROMPT_VERSION
    assert [f.name for f in result.path.parent.iterdir()] == ["2026-12-30.md"]  # no JSON copy
    assert grouped_store.purged_at == [NOW]


def test_unchanged_topics_are_not_sent_again(grouped_store: MemoryStore, tmp_path: Path) -> None:
    builder(grouped_store, tmp_path, FakeLLM("gemini")).run("Phone X")
    more = [row("c9", "negative", [("battery", "negative")])]
    grouped_store.add_comments(PRODUCT, "v4", more)
    llm = FakeLLM("gemini")
    lines: list[str] = []
    result = builder(grouped_store, tmp_path, llm, lines=lines).run("Phone X")
    assert (result.cards_new, result.cards_reused) == (["battery"], ["camera"])
    assert len(llm.calls) == 1
    assert lines == ["[1/2] battery: new card (gemini:gemini-model)",
                     "[2/2] camera: unchanged, saved card reused"]


def test_a_failed_card_does_not_stop_the_report(grouped_store: MemoryStore, tmp_path: Path) -> None:
    llm = FakeLLM("gemini", LLMRequestError("gemini: refused"))
    result = builder(grouped_store, tmp_path, llm).run("Phone X")
    assert result.failed == {"camera": "gemini: refused"}
    assert result.cards_new == ["battery"]
    report = result.path.read_text(encoding="utf-8")
    assert "*Summary not available this time: gemini: refused.*" in report


def test_when_every_provider_is_out_the_rest_wait(
    grouped_store: MemoryStore, tmp_path: Path
) -> None:
    llm = FakeLLM("gemini", ProviderExhaustedError("gemini: used up"))
    result = builder(grouped_store, tmp_path, llm).run("Phone X")
    assert result.stopped == "gemini: used up"
    assert set(result.failed) == {"camera", "battery"}
    assert len(llm.calls) == 1
    assert result.path.is_file()


def test_backup_and_notes(grouped_store: MemoryStore, tmp_path: Path) -> None:
    main = FakeLLM("gemini", ProviderExhaustedError("gemini: used up"))
    backup = FakeLLM("groq", answer(dislikes=[{"text": "x", "sources": ["C1", "C77"]}]))
    result = builder(grouped_store, tmp_path, main, backup).run("Phone X")
    assert result.cards_new == ["camera", "battery"]
    assert "camera: dislikes: unknown source IDs dropped: C77" in result.notes
    assert any("have no standard topic yet" in n for n in result.notes)  # from totals


class ThreadLLM(FakeLLM):
    """Runs `handle(topic number)` before answering; it may block or raise."""

    def __init__(self, name: str, handle: Callable[[int], None]) -> None:
        super().__init__(name)
        self.handle = handle

    def complete(self, system: str, turns: list[Turn], schema: dict[str, Any]) -> LLMReply:
        topic = re.search(r"Topic: topic(\d)", turns[0].text)
        assert topic is not None
        reply = super().complete(system, turns, schema)
        self.handle(int(topic.group(1)))
        return reply


@pytest.fixture
def eight_topics() -> MemoryStore:
    """One comment for each of topic0 to topic7."""
    store = MemoryStore()
    names = [f"topic{n}" for n in range(8)]
    store.add_comments(PRODUCT, "v1", [
        row(f"c{n}", "negative", [(name, "negative")]) for n, name in enumerate(names)])
    made = NOW.isoformat()
    topic_map = TopicMap(PRODUCT, {n: [n] for n in names}, [], "gemini:m", "t1", made, made)
    store.save_topic_map(topic_map.to_record())
    return store


def test_cards_are_in_topic_order_however_the_calls_finish(
    eight_topics: MemoryStore, tmp_path: Path
) -> None:
    finished = [threading.Event() for _ in range(8)]

    def check(n: int) -> None:
        if n == 2:
            raise LLMRequestError("gemini: refused")

    def backwards(n: int) -> None:
        """Each group of 4 calls finishes last one first, which needs 4 at the same time."""
        if n % 4 != 3:
            assert finished[n + 1].wait(10)
        finished[n].set()
        check(n)

    seen = []
    for workers, handle in ((1, check), (LLM_WORKERS, backwards)):
        lines: list[str] = []
        eight_topics.cards.clear()
        result = builder(eight_topics, tmp_path, ThreadLLM("gemini", handle), lines=lines,
                         workers=workers).run(PRODUCT)
        seen.append((result, lines, eight_topics.cards[PRODUCT],
                     result.path.read_text(encoding="utf-8")))
    assert seen[0] == seen[1]
    assert seen[1][0].cards_new == [f"topic{n}" for n in range(8) if n != 2]
    assert seen[1][0].failed == {"topic2": "gemini: refused"}


def test_providers_out_or_ctrl_c_while_cards_are_in_flight(
    eight_topics: MemoryStore, tmp_path: Path
) -> None:
    last_done = threading.Event()

    def used_up(n: int) -> None:
        if n == 3:
            last_done.set()
        else:
            assert last_done.wait(10)
            raise ProviderExhaustedError("used up")

    lines: list[str] = []
    llm = ThreadLLM("gemini", used_up)
    result = builder(eight_topics, tmp_path, llm, lines=lines, workers=LLM_WORKERS).run(PRODUCT)
    assert (result.cards_new, result.stopped) == (["topic3"], "used up")
    assert list(result.failed) == [f"topic{n}" for n in range(8) if n != 3]
    assert lines == ["[1/8] topic0: not done, used up",
                     "[4/8] topic3: new card (gemini:gemini-model)"]
    assert len(llm.calls) <= LLM_WORKERS + 1

    release = threading.Event()

    def interrupted(n: int) -> None:
        if n == 4:  # topic3 is saved, so topic4 is among the first calls
            _thread.interrupt_main()
        release.wait(30)

    with pytest.raises(KeyboardInterrupt):
        builder(eight_topics, tmp_path, ThreadLLM("gemini", interrupted),
                workers=LLM_WORKERS).run(PRODUCT)
    release.set()
    assert [c["topic"] for c in eight_topics.cards[PRODUCT]] == ["topic3"]  # unchanged


def test_report_errors(store: MemoryStore, tmp_path: Path) -> None:
    with pytest.raises(NoTopicsError):
        builder(store, tmp_path, FakeLLM("gemini")).run("Phone X")
    with pytest.raises(NothingToCountError):
        builder(MemoryStore(), tmp_path, FakeLLM("gemini")).run("Phone X")
    assert list(tmp_path.iterdir()) == []


def test_default_builder_uses_only_providers_with_keys() -> None:
    assert [c.provider for c in REPORT_PROVIDERS] == ["gemini", "groq"]
    built = default_report_builder(Settings(groq_api_key="test-key"), lambda line: None,
                                   MemoryStore())
    assert [name for name, _ in built._failover._workers] == ["groq"]


def test_report_with_the_real_database(tmp_path: Path, built_db: Engine) -> None:
    store = Store(built_db)
    now = NOW.isoformat()
    store.save_run({
        "summary": {"product": PRODUCT, "keywords": [], "started_at": now},
        "videos": [{
            "details": {"video_id": "v1", "title": "A look"},
            "comments": {"video_id": "v1", "status": "ok", "comments": [
                {"comment_id": "c1", "text": "the camera is blurry", "like_count": 3,
                 "published_at": "2026-10-14T10:00:00Z"}]},
            "transcript": {"video_id": "v1", "status": "no_captions", "transcript": None},
        }],
    })
    labelled = row("c1", "negative", [("camera", "negative")])
    store.save_comment_labels({
        "product": PRODUCT, "video_id": "v1", "prompt_version": "c1", "created_at": now,
        "comments": [{**labelled, "text": "", "copies": 0, "model": "gemini:m", "error": ""}],
    })
    store.save_topic_map(a_topic_map().to_record())

    result = builder(store, tmp_path, FakeLLM("gemini")).run(PRODUCT)
    assert result.cards_new == ["camera"]
    assert '"the camera is blurry"' in result.path.read_text(encoding="utf-8")

    again = FakeLLM("gemini")
    result = builder(store, tmp_path, again).run(PRODUCT)
    assert (result.cards_new, result.cards_reused, again.calls) == ([], ["camera"], [])
