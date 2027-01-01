from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import Engine, select

from launch_radar.daily import Done
from launch_radar.db import DatabaseError, connect, require_up_to_date
from launch_radar.db.models import AspectScore, Comment, Extraction, Product, Run, Transcript, Video
from launch_radar.db.store import Store, parse_time
from launch_radar.preprocess import prepare_run
from launch_radar.report import Card
from launch_radar.window import WatchedProduct, Window

DAY1 = datetime(2027, 1, 1, 8, 0, tzinfo=UTC)
DAY2 = DAY1 + timedelta(days=1)
V1, V2 = "aaaaaaaaaa1", "aaaaaaaaaa2"


def video(
    video_id: str = V1, *, transcript: str | None = "good phone", comments: int = 2,
    transcript_status: str = "no_captions", comments_status: str = "ok", **details: Any,
) -> dict[str, Any]:
    return {
        "details": {
            "video_id": video_id, "title": f"Review {video_id}", "description": "",
            "channel_title": "c", "published_at": "2026-12-30T10:00:00Z", "duration_s": 60,
            "views": 5_000_000_000, "likes": None, "comment_count": comments, **details},
        "comments": {"video_id": video_id, "status": comments_status, "comments": [
            {"comment_id": f"{video_id}-{n}", "video_id": video_id,
             "text": f"the camera is good {n}", "like_count": n,
             "published_at": "2026-12-31T10:00:00Z"} for n in range(comments)]},
        "transcript": {
            "video_id": video_id, "status": "ok" if transcript else transcript_status,
            "transcript": {"video_id": video_id, "language": "en", "caption_type": "auto",
                           "text": transcript} if transcript else None},
        "data_quality": "",
    }


def run(at: datetime, *videos: dict[str, Any], product: str = "Phone X") -> dict[str, Any]:
    return {
        "schema": 1,
        "summary": {
            "product": product, "keywords": ["camera"], "started_at": at.isoformat(),
            "finished_at": (at + timedelta(minutes=1)).isoformat(),
            "stage_seconds": {"search": 1.5}, "counts": {"videos": len(videos)},
            "quota": {"search_calls_used": 3, "units_used": 52}},
        "videos": list(videos),
    }


def labels(at: datetime, *rows: dict[str, Any], version: str = "c1") -> dict[str, Any]:
    return {"source_type": "comments", "video_id": V1, "product": "Phone X",
            "prompt_version": version, "created_at": at.isoformat(), "comments": list(rows)}


def label(n: int, **changes: Any) -> dict[str, Any]:
    return {"comment_id": f"{V1}-{n}", "text": "not stored", "language": "en", "like_count": 7,
            "published_at": "2026-12-31T10:00:00Z", "copies": 1, "status": "ok",
            "sentiment": "positive", "aspects": [{"name": "camera", "sentiment": "positive"}],
            "red_flag": None, "model": "gemini:x", "error": "", **changes}


def analysis(at: datetime, *, version: str = "v2", status: str = "ok") -> dict[str, Any]:
    flag = {"type": "safety", "evidence": "गरम 😅"}
    return {
        "source_type": "video", "video_id": V1, "product": "Phone X", "language": "hi",
        "caption_type": "auto", "prompt_version": version, "created_at": at.isoformat(),
        "status": status,
        "combined": {"overall_sentiment": "neutral", "claims": [], "red_flags": [flag],
                     "aspects": [{"name": "b", "sentiment": "negative", "evidence": "x"},
                                 {"name": "a", "sentiment": "positive", "evidence": "y"}]},
        "pieces": [{"part": 1, "status": "ok", "model": "gemini:x", "quotes_checked": 2}],
    }


@pytest.fixture
def store(built_db: Engine) -> Store:
    return Store(built_db)


def rows(engine: Engine, model: Any) -> list[Any]:
    with engine.connect() as connection:
        return list(connection.execute(select(model.__table__).order_by(model.id)))


def loaded(store: Store, product: str = "Phone X") -> dict[str, Any]:
    record = store.load_run(product)
    assert record is not None
    return record


@pytest.mark.parametrize("value, expected", [
    ("2026-10-14T08:00:00Z", datetime(2026, 10, 14, 8, tzinfo=UTC)),
    ("2026-10-14T08:00:00", datetime(2026, 10, 14, 8, tzinfo=UTC)),
    ("", None), (None, None), ("yesterday", None),
])
def test_parse_time(value: Any, expected: datetime | None) -> None:
    assert parse_time(value) == expected


# --- runs -----------------------------------------------------------------------------


def test_a_run_comes_back_as_it_was(store: Store) -> None:
    record = run(DAY1, video(V2), video(V1, transcript=None, comments=0))
    store.save_run(record)
    back = loaded(store, "phone  x")  # the same product, written differently
    assert back["summary"] == record["summary"]
    assert [v["details"]["video_id"] for v in back["videos"]] == [V2, V1]  # search order
    for before, after in zip(record["videos"], back["videos"], strict=True):
        assert {**after, "data_quality": ""} == before
    assert [v["data_quality"] for v in back["videos"]] == ["full", "partial"]
    assert prepare_run(back) == prepare_run(record)


def test_saving_a_run_twice_adds_nothing(store: Store, built_db: Engine) -> None:
    for _ in range(2):
        store.save_run(run(DAY1, video()))
    assert [len(rows(built_db, m)) for m in (Product, Run, Video, Transcript, Comment)] == [
        1, 1, 1, 1, 2]


def test_only_the_newest_run_is_loaded_but_older_videos_are_kept(
    store: Store, built_db: Engine
) -> None:
    store.save_run(run(DAY2, video(V2)))
    store.save_run(run(DAY1, video(V1)))
    assert [v["details"]["video_id"] for v in loaded(store)["videos"]] == [V2]
    assert len(rows(built_db, Video)) == 2


def test_a_blocked_transcript_or_failed_comments_never_replace_saved_ones(store: Store) -> None:
    store.save_run(run(DAY1, video()))
    store.save_run(run(DAY2, video(transcript=None, transcript_status="blocked", comments=0,
                                   comments_status="error", title="New title")))
    saved = loaded(store)["videos"][0]
    assert saved["transcript"]["transcript"]["text"] == "good phone"
    assert saved["transcript"]["status"] == saved["comments"]["status"] == "ok"
    assert len(saved["comments"]["comments"]) == 2
    assert saved["data_quality"] == "full"
    assert saved["details"]["title"] == "New title"


def test_an_older_run_fills_gaps_but_never_replaces_newer_data(store: Store) -> None:
    store.save_run(run(DAY2, video(transcript=None, transcript_status="blocked", comments=1,
                                   title="New")))
    store.save_run(run(DAY1, video(title="Old", transcript="from day 1", comments=2)))
    saved = loaded(store)["videos"][0]
    assert saved["details"]["title"] == "New"
    assert saved["transcript"]["status"] == "ok"  # blocked on day 2, known from day 1
    assert saved["transcript"]["transcript"]["text"] == "from day 1"
    assert len(saved["comments"]["comments"]) == 2


def test_the_same_video_in_two_products_is_kept_apart(store: Store, built_db: Engine) -> None:
    store.save_run(run(DAY1, video()))
    store.save_run(run(DAY1, video(), product="Phone Y"))
    assert len(rows(built_db, Video)) == 2
    assert loaded(store)["summary"]["product"] == "Phone X"


def test_odd_text_is_saved(store: Store, built_db: Engine) -> None:
    odd = video(title="a\x00b", published_at="", description="Sponsored by X")
    odd["comments"]["comments"] += [dict(odd["comments"]["comments"][0])]  # listed twice
    odd["comments"]["comments"][1]["text"] = "कैमरा अच्छा है 😅\x00"
    store.save_run(run(DAY1, odd))
    saved = loaded(store)["videos"][0]
    assert saved["details"]["title"] == "ab" and saved["details"]["published_at"] == ""
    assert [c["text"] for c in saved["comments"]["comments"]][1] == "कैमरा अच्छा है 😅"
    assert [c.language for c in rows(built_db, Comment)] == ["en", "hi"]
    assert rows(built_db, Video)[0].is_sponsored_hint


def test_unknown_product_has_nothing(store: Store) -> None:
    assert store.load_run("Phone X") is None
    assert store.load_topic_map("Phone X") is None
    assert store.load_extractions("Phone X") == [] == store.load_cards("Phone X")


def test_a_broken_run_saves_nothing(store: Store, built_db: Engine) -> None:
    broken = video(V2)
    del broken["transcript"]
    with pytest.raises(KeyError):
        store.save_run(run(DAY1, video(V1), broken))
    assert rows(built_db, Product) == rows(built_db, Video) == []


# --- extractions ------------------------------------------------------------------------


def test_a_video_analysis_comes_back_with_its_date_and_sponsorship(store: Store) -> None:
    store.save_run(run(DAY1, video(description="Sponsored by X")))
    record = analysis(DAY1)
    store.save_video_extraction(record)
    (back,) = store.load_extractions("Phone X")
    assert {k: back[k] for k in record} == record
    assert back["published_at"] == "2026-12-30T10:00:00Z"
    assert back["sponsor_group"] == "sponsored"


def test_labels_come_back_with_the_comment_text(store: Store) -> None:
    store.save_run(run(DAY1, video()))
    flagged = label(1, red_flag="safety")
    saved = store.save_comment_labels(
        labels(DAY1, label(0), flagged, label(2, status="failed", sentiment=None)))
    assert saved == 2  # the failed one is tried again next time
    (back,) = store.load_extractions("Phone X")
    assert (back["video_id"], back["sponsor_group"]) == (V1, "organic")
    assert back["comments"] == [
        {**label(0), "text": "the camera is good 0", "prompt_version": "c1"},
        {**flagged, "text": "the camera is good 1", "prompt_version": "c1"}]


def test_only_the_newest_analysis_counts(store: Store, built_db: Engine) -> None:
    store.save_video_extraction(analysis(DAY1, version="v1"))
    store.save_video_extraction(analysis(DAY2, version="v2"))
    store.save_comment_labels(labels(DAY1, label(0), label(1)))
    store.save_comment_labels(labels(DAY2, label(0, sentiment="negative"), version="c2"))
    video_record, comments = store.load_extractions("Phone X")
    assert video_record["prompt_version"] == "v2"
    assert {r["comment_id"]: (r["sentiment"], r["prompt_version"])
            for r in comments["comments"]} == {
        f"{V1}-0": ("negative", "c2"), f"{V1}-1": ("positive", "c1")}
    assert len(rows(built_db, Extraction)) == 5  # the old ones are still there


def test_an_older_analysis_never_replaces_a_newer_one(store: Store) -> None:
    store.save_video_extraction(analysis(DAY2))
    store.save_video_extraction(analysis(DAY1, status="failed"))
    assert store.load_extractions("Phone X")[0]["status"] == "ok"


def test_an_analysis_without_its_video_is_unknown_not_organic(store: Store) -> None:
    store.save_video_extraction(analysis(DAY1))
    (back,) = store.load_extractions("Phone X")
    assert (back["published_at"], back["sponsor_group"]) == ("", "unknown")


def test_a_video_with_no_usable_answer_has_no_verdict(store: Store) -> None:
    record = analysis(DAY1, status="failed")
    record["combined"] = {"overall_sentiment": None, "aspects": [], "claims": [], "red_flags": []}
    store.save_video_extraction(record)
    (back,) = store.load_extractions("Phone X")
    assert back["combined"] == record["combined"]


# --- topics and cards ---------------------------------------------------------------------


def test_topic_map_is_replaced_and_keeps_its_order(store: Store) -> None:
    record = {
        "product": "Phone X", "model": "gemini:x", "prompt_version": "t1",
        "created_at": DAY1.isoformat(), "updated_at": DAY2.isoformat(),
        "topics": [{"name": "screen", "members": ["screen", "display"]},
                   {"name": "battery", "members": ["battery"]}],
        "other": ["music"]}
    store.save_topic_map({**record, "topics": [], "other": ["old"]})
    store.save_topic_map(record)
    assert store.load_topic_map("Phone X") == record


def test_a_product_is_watched_completed_and_watched_again(store: Store) -> None:
    window = Window.from_launch(date(2027, 1, 15))
    assert store.load_product("Phone X") is None
    assert store.watch_product("Phone X", window, ["camera"]) == WatchedProduct(
        "Phone X", ("camera",), window)
    store.complete_product("phone x")
    saved = store.load_product("Phone X")
    assert saved is not None and saved.completed
    later = Window.from_launch(date(2027, 3, 1))
    assert store.watch_product("Phone X", later) == WatchedProduct("Phone X", ("camera",), later)
    assert [p.name for p in store.load_products()] == ["Phone X"]


def test_a_run_changes_the_keywords_only_when_the_product_is_not_watched(store: Store) -> None:
    store.save_run(run(DAY1, video()))
    before = store.load_product("Phone X")
    assert before is not None and before.window is None
    store.watch_product("Phone X", Window.from_launch(date(2027, 1, 15)), ["price"])
    store.save_run(run(DAY2, video()))
    after = store.load_product("Phone X")
    assert after is not None and after.keywords == ("price",) != before.keywords


def test_the_history_has_good_failed_and_killed_runs(store: Store) -> None:
    for day, product in ((0, "Phone X"), (1, "Phone X"), (2, "Phone X"), (2, "Phone Y")):
        store.start_run(product, DAY1 + timedelta(days=day), search_calls=5, units=51)
    store.save_run(run(DAY1, video()))  # closes the first one
    store.fail_run("Phone X", DAY2, DAY2 + timedelta(minutes=2), "could not reach YouTube",
                   search_calls=1, units=0)

    killed, failed, ok = store.load_history("phone x")
    assert (ok.status, ok.videos, ok.search_calls, ok.units) == ("ok", 1, 3, 52)
    assert (failed.status, failed.error, failed.search_calls) == (
        "failed", "could not reach YouTube", 1)
    assert (killed.status, killed.finished_at, killed.units) == ("running", None, 51)
    assert len(store.load_history("Phone X", limit=1)) == 1
    assert loaded(store)["summary"]["started_at"] == run(DAY1)["summary"]["started_at"]

    # All products count, and a killed run counts as the most it may have used.
    assert store.quota_used_since(DAY1) == (3 + 1 + 5 + 5, 52 + 0 + 51 + 51)
    assert store.quota_used_since(DAY2 + timedelta(minutes=1)) == (1 + 5 + 5, 51 + 51)
    assert store.quota_used_since(DAY1 + timedelta(days=9)) == (0, 0)


def test_scores_are_replaced_per_product(store: Store, built_db: Engine) -> None:
    def score(day: str | None, positive: int, **extra: str) -> dict[str, Any]:
        return {"date": day, "language": "en", "source": "comment", "group": "organic",
                "positive": positive, "neutral": 0, "negative": 1, **extra}

    store.save_scores("Phone X", [score("2026-10-14", 1, aspect="camera")], [score(None, 2)])
    store.save_scores("Phone Y", [score("2026-10-14", 9, aspect="camera")], [])
    store.save_scores("Phone X", [score("2026-10-15", 3, aspect="price")], [score(None, 4)])

    found = [(r.aspect, r.day and r.day.isoformat(), r.sponsor_group, r.positive)
             for r in rows(built_db, AspectScore)]
    assert sorted(found, key=str) == [("camera", "2026-10-14", "organic", 9),
                                      ("price", "2026-10-15", "organic", 3),
                                      (None, None, "organic", 4)]
    store.save_scores("Phone X", [], [])
    assert len(rows(built_db, AspectScore)) == 1


def test_cards_are_replaced_and_still_readable_as_cards(store: Store) -> None:
    source = {"kind": "comment", "item_id": "c", "video_id": V1, "text": "great", "likes": 3,
              "sentiment": "positive"}
    card = {"topic": "camera", "summary": "s", "dislikes": [], "requests": [], "notes": ["n"],
            "likes": [{"text": "sharp", "sources": [source]}], "comments_sent": 1,
            "comments_total": 2, "reviewer_quotes_sent": 0, "model": "m",
            "prompt_version": "s1", "fingerprint": "f", "created_at": DAY1.isoformat()}
    store.save_cards("Phone X", [card, {**card, "topic": "price"}])
    store.save_cards("Phone X", [card])
    assert store.load_cards("Phone X") == [card]
    assert Card.from_record(store.load_cards("Phone X")[0]).to_record() == card


# --- the 30-day deletion -------------------------------------------------------------------


def test_purge_goes_by_the_real_fetch_time(store: Store, built_db: Engine) -> None:
    old = DAY1 - timedelta(days=5)  # from the cache, fetched before the run
    store.save_run(run(DAY1, video()), {("comments", V1): old, ("transcript", V1): DAY1})
    store.save_video_extraction(analysis(DAY2))
    store.save_comment_labels(labels(DAY2, label(0)))

    gone = store.purge(DAY1 + timedelta(days=29))
    assert gone == {"comments": 2, "transcripts": 0, "videos": 0, "extractions": 0,
                    "topic_cards": 0}
    assert store.load_extractions("Phone X")[1]["comments"][0]["text"] == ""

    gone = store.purge(DAY1 + timedelta(days=30, hours=1))
    assert (gone["videos"], gone["extractions"]) == (1, 0)
    assert rows(built_db, Transcript) == []
    assert "video_ids" not in rows(built_db, Run)[0].stats  # the run's numbers stay
    assert rows(built_db, Run)[0].stats["counts"] == {"videos": 1}
    after = store.load_extractions("Phone X")
    assert after[0]["sponsor_group"] == after[1]["sponsor_group"] == "organic"
    assert after[1]["comments"][0]["published_at"] == "2026-12-31T10:00:00Z"

    assert store.purge(DAY1 + timedelta(days=32))["extractions"] == 2


def test_purge_refuses_negative_days(store: Store) -> None:
    with pytest.raises(ValueError):
        store.purge(DAY1, days=-1)


# --- when the database is not ready ---------------------------------------------------------


def test_old_tables_are_refused_with_the_fix(empty_db: Engine) -> None:
    with pytest.raises(DatabaseError, match="launch-radar db upgrade"):
        require_up_to_date(empty_db)


def test_database_down_is_a_plain_error() -> None:
    store = Store(connect("postgresql://radar:s3cret@127.0.0.1:1/launch_radar"))
    with pytest.raises(DatabaseError, match="cannot connect") as caught:
        store.load_run("Phone X")
    assert "s3cret" not in str(caught.value)


# --- what the scheduled runs have done -----------------------------------------------


def monitoring_run(at: datetime) -> dict[str, Any]:
    record = run(at)
    record["summary"]["counts"]["monitoring_run"] = 1
    return record


def test_done_follows_the_newest_monitoring_run(store: Store) -> None:
    assert store.load_done("Phone X") == Done()
    store.save_run(run(DAY1))  # a one-time look is not monitoring
    assert store.load_done("Phone X") == Done()

    first, second = DAY1 + timedelta(hours=1), DAY2
    store.save_run(monitoring_run(first))
    assert store.load_done("Phone X") == Done(first)
    store.mark_analysed("phone x", first, first)
    store.mark_reported("Phone X", first, first)
    assert store.load_done("Phone X") == Done(first, True, first)

    store.save_run(monitoring_run(second))  # not analysed yet, and the report stays known
    assert store.load_done("Phone X") == Done(second, False, first)
    store.start_run("Phone X", DAY2 + timedelta(days=1), search_calls=1, units=1)
    assert store.load_done("Phone X") == Done(second, False, first)


def test_marks_keep_the_other_run_numbers_and_survive_the_purge(store: Store) -> None:
    store.save_run(monitoring_run(DAY1))
    store.mark_analysed("Phone X", DAY1, DAY2)
    store.purge(DAY1 + timedelta(days=40))
    assert store.load_done("Phone X") == Done(DAY1, True)
    assert store.load_history("Phone X")[0].status == "ok"


def test_only_one_run_holds_the_lock_and_it_is_given_back(built_db: Engine) -> None:
    other = connect(built_db.url.render_as_string(hide_password=False))
    try:
        with Store(built_db).run_lock() as mine:
            with Store(other).run_lock() as second:
                assert (mine, second) == (True, False)
            with Store(other).run_lock() as again:
                assert not again  # a refused one gives nothing back
        with Store(other).run_lock() as later:
            assert later
    finally:
        other.dispose()


def test_the_lock_needs_a_database() -> None:
    store = Store(connect("postgresql://u:secret@127.0.0.1:1/x"))
    with pytest.raises(DatabaseError) as error, store.run_lock():
        pass
    assert "secret" not in str(error.value)
