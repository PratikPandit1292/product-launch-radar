import io
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine

import dbtools
from launch_radar.cli import main
from launch_radar.config import Settings
from launch_radar.db import DatabaseUnavailableError, connect
from launch_radar.db.importer import Importer, ImportResult
from launch_radar.db.models import Comment
from launch_radar.db.store import Store
from test_store import DAY1, DAY2, V1, V2, analysis, label, labels, rows, run, video


def write(path: Path, record: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def topics(at: str, name: str = "camera") -> dict[str, Any]:
    return {"product": "Phone X", "model": "m", "prompt_version": "t1", "created_at": at,
            "updated_at": at, "topics": [{"name": name, "members": ["camera"]}], "other": []}


def cards(at: str, summary: str = "s") -> dict[str, Any]:
    return {"product": "Phone X", "cards": [{
        "topic": "camera", "summary": summary, "dislikes": [], "likes": [], "requests": [],
        "notes": [], "comments_sent": 1, "comments_total": 1, "reviewer_quotes_sent": 0,
        "model": "m", "prompt_version": "s1", "fingerprint": "f", "created_at": at}]}


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """A small `data/` folder: two runs, one analysis, labels, topics and one card."""
    write(tmp_path / "runs/phone-x/1.json", run(DAY1, video(V1)))
    write(tmp_path / "runs/phone-x/2.json", run(DAY2, video(V2), video(V1)))
    write(tmp_path / f"extractions/phone-x/{V1}.json", analysis(DAY2))
    write(tmp_path / f"extractions/phone-x/{V1}.comments.json", labels(DAY2, label(0)))
    write(tmp_path / "topics/phone-x.json", topics(DAY2.isoformat()))
    write(tmp_path / "reports/phone-x/cards.json", cards(DAY2.isoformat()))
    return tmp_path


def import_(engine: Engine, data: Path, days_later: int = 1) -> ImportResult:
    return Importer(Store(engine), data, lambda: DAY2 + timedelta(days=days_later)).run()


def test_everything_is_copied_and_repeating_changes_nothing(
    built_db: Engine, data: Path
) -> None:
    first = import_(built_db, data)
    assert first.counts == {"runs": 2, "video_extractions": 1, "comment_files": 1,
                            "comment_labels": 1, "topic_maps": 1, "report_cards": 1}
    assert first.skipped == first.kept == [] and not any(first.purged.values())
    store = Store(built_db)

    def everything() -> list[Any]:
        return [store.load_run("Phone X"), store.load_extractions("Phone X"),
                store.load_topic_map("Phone X"), store.load_cards("Phone X")]

    before = everything()
    assert all(before)
    assert import_(built_db, data).counts == first.counts
    assert everything() == before


def test_a_broken_file_is_listed_and_the_rest_goes_on(built_db: Engine, data: Path) -> None:
    (data / "runs/phone-x/0.json").write_text("{half", encoding="utf-8")
    write(data / "extractions/phone-x/bad.json", {"source_type": "video"})
    write(data / "extractions/phone-x/list.json", [])
    write(data / f"extractions/phone-x/{V2}.json", {**analysis(DAY2), "status": "odd"})
    result = import_(built_db, data)
    assert len(result.skipped) == 4 and result.counts["runs"] == 2
    assert any("refused the change (CheckViolation)" in line for line in result.skipped)


def test_newer_topics_and_cards_in_the_database_are_kept(built_db: Engine, data: Path) -> None:
    later, store = (DAY2 + timedelta(hours=1)).isoformat(), Store(built_db)
    store.save_topic_map(topics(later, "photos"))
    store.save_cards("Phone X", cards(later, "newer")["cards"])
    assert len(import_(built_db, data).kept) == 2
    saved = store.load_topic_map("Phone X")
    assert saved is not None and saved["topics"][0]["name"] == "photos"
    assert store.load_cards("Phone X")[0]["summary"] == "newer"


def test_the_cache_says_when_comments_were_really_fetched(built_db: Engine, data: Path) -> None:
    fetched = DAY1 - timedelta(days=3)
    write(data / f"cache/comments/{V1}.json", {
        "schema": 1, "fetched_at": fetched.isoformat(),
        "data": video(V1)["comments"]})
    import_(built_db, data)
    assert {(c.comment_id[:11], c.fetched_at) for c in rows(built_db, Comment)} == {
        (V1, fetched), (V2, DAY2)}


def test_the_run_file_itself_can_say_when_parts_were_fetched(
    built_db: Engine, tmp_path: Path
) -> None:
    fetched = DAY1 - timedelta(days=3)
    write(tmp_path / "runs/phone-x/1.json", {
        **run(DAY1, video(V1), video(V2)),
        "fetched_at": {"comments": {V1: fetched.isoformat()}, "transcript": {}}})
    import_(built_db, tmp_path)
    assert {(c.comment_id[:11], c.fetched_at) for c in rows(built_db, Comment)} == {
        (V1, fetched), (V2, DAY1)}


def test_a_run_file_with_purged_parts_is_still_imported(
    built_db: Engine, tmp_path: Path
) -> None:
    purged = video(V1)
    purged["comments"] = {"video_id": V1, "status": "purged", "comments": []}
    purged["transcript"] = {"video_id": V1, "status": "purged", "transcript": None}
    write(tmp_path / "runs/phone-x/1.json", run(DAY1, purged, video(V2)))
    result = import_(built_db, tmp_path)
    assert result.skipped == [] and result.counts["runs"] == 1


def test_data_over_30_days_is_not_kept(built_db: Engine, data: Path) -> None:
    result = import_(built_db, data, days_later=31)
    assert result.purged["videos"] == 2 and result.purged["extractions"] == 2
    assert Store(built_db).load_extractions("Phone X") == []


def test_a_lost_database_stops_the_import(data: Path) -> None:
    engine = connect("postgresql://radar:s3cret@127.0.0.1:1/launch_radar")
    with pytest.raises(DatabaseUnavailableError):
        Importer(Store(engine), data).run()


def cli(folder: Path) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    url = dbtools.test_database_url()
    code = main(["db", "import", "--data", str(folder)],
                load_settings=lambda: Settings(database_url=url), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_cli_import(built_db: Engine, data: Path) -> None:
    (data / "topics/phone-x.json").write_text("", encoding="utf-8")
    code, out, err = cli(data)
    assert (code, err) == (0, "")
    assert "Imported    : 2 runs, 1 video analyses, 1 comment labels, 0 topic maps" in out
    assert "Skipped     : " in out and "  runs " in out


def test_cli_import_needs_the_folder_and_the_tables(empty_db: Engine, tmp_path: Path) -> None:
    code, _, err = cli(tmp_path / "nowhere")
    assert code == 2 and "no such folder" in err
    code, _, err = cli(tmp_path)
    assert code == 1 and "launch-radar db upgrade" in err
