import csv
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from launch_radar.goldset import (
    COMMENT_LABEL_COLUMNS,
    COMMENT_SHEET_COLUMNS,
    COMPARISON_VIDEOS,
    VIDEO_LABEL_COLUMNS,
    main,
    newest_runs,
    pick_comments,
    pick_videos,
    purge_old_sheets,
    read_sheet,
)
from launch_radar.preprocess import Language, PreparedComment

NOW = datetime(2026, 12, 26, 10, 0, tzinfo=UTC)
TEXTS: dict[str, str] = {
    "en": "The camera is really good",
    "hinglish": "camera mast hai bhai",
    "hi": "कैमरा बहुत अच्छा है",
}


def prepared(comment_id: str, language: Language) -> PreparedComment:
    return PreparedComment(comment_id, "v", "text", 0, "", language)


def comment(comment_id: str, language: str) -> dict[str, Any]:
    return {
        "comment_id": comment_id,
        "video_id": "x",
        "text": f"{TEXTS[language]} {comment_id}",
        "like_count": 0,
        "published_at": "2026-12-20T10:00:00Z",
    }


def write_run(runs_dir: Path, product: str, slug: str, counts: dict[str, int],
              video_id: str = "vid00000001") -> None:
    folder = runs_dir / slug
    folder.mkdir(parents=True, exist_ok=True)
    comments = [
        comment(f"{slug}-{lang}-{i:03d}", lang) for lang, n in counts.items() for i in range(n)
    ]
    run = {
        "summary": {"product": product},
        "videos": [
            {
                "details": {"video_id": video_id, "title": f"{product} review",
                            "description": ""},
                "comments": {"comments": comments},
                "transcript": {"transcript": {"language": "hi", "text": "x"}},
            }
        ],
    }
    (folder / "2026-12-01T00-00-00Z.json").write_text("{}", encoding="utf-8")  # older
    (folder / "2026-12-20T00-00-00Z.json").write_text(json.dumps(run), encoding="utf-8")


def run_main(argv: list[str], tmp_path: Path, now: datetime = NOW) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        argv,
        runs_dir=tmp_path / "runs",
        sheets_dir=tmp_path / "sheets",
        labels_dir=tmp_path / "labels",
        clock=lambda: now,
        out=out,
        err=err,
    )
    return code, out.getvalue(), err.getvalue()


def setup_runs(tmp_path: Path) -> None:
    write_run(tmp_path / "runs", "Phone", "phone", {"en": 50, "hinglish": 30, "hi": 1},
              video_id=COMPARISON_VIDEOS[0])
    write_run(tmp_path / "runs", "Car", "car", {"en": 50, "hinglish": 30, "hi": 2})


def sheet_rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def fill(path: Path, column: str, values: dict[int, str], delimiter: str = ",") -> None:
    """Put `values` (data row number from 1 -> text) into `column`, keeping the rest."""
    rows = sheet_rows(path)
    index = rows[0].index(column)
    for n, value in values.items():
        rows[n][index] = value
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle, delimiter=delimiter).writerows(rows)


# --- picking -----------------------------------------------------------------------


def test_pick_comments_takes_turns_and_fills_in() -> None:
    by_product = {
        "B": [prepared(f"b{i}", "en") for i in range(5)] + [prepared("bh", "hi")],
        "A": [prepared(f"a{i}", "en") for i in range(2)],
    }
    picked = pick_comments(by_product, {"en": 6, "hinglish": 2, "hi": 3}, seed=1)
    products = [p.product for p in picked]
    assert products[:4] == ["A", "B", "A", "B"]  # turns, in product-name order
    assert products[4:6] == ["B", "B"]  # A ran out, B fills in
    assert [p.comment.comment_id for p in picked][6:] == ["bh"]  # only one hi exists
    assert len({p.comment.comment_id for p in picked}) == 7


def test_pick_comments_is_repeatable() -> None:
    by_product = {"A": [prepared(f"a{i:02d}", "en") for i in range(30)]}
    first = pick_comments(by_product, {"en": 10})
    assert first == pick_comments({"A": list(reversed(by_product["A"]))}, {"en": 10})
    assert first != pick_comments(by_product, {"en": 10}, seed=2)


def test_pick_videos_uses_run_details_and_keeps_missing_ones() -> None:
    run = {
        "summary": {"product": "Phone"},
        "videos": [
            {"details": {"video_id": COMPARISON_VIDEOS[1], "title": "T"},
             "transcript": {"transcript": {"language": "en"}}},
            {"details": {"video_id": "not-in-list"}},
        ],
    }
    videos = pick_videos([run, {}])
    assert [v.video_id for v in videos] == list(COMPARISON_VIDEOS)
    assert (videos[1].product, videos[1].language, videos[1].title) == ("Phone", "en", "T")
    assert (videos[0].product, videos[0].title) == ("", "")


def test_newest_runs(tmp_path: Path) -> None:
    assert newest_runs(tmp_path / "missing") == []
    setup_runs(tmp_path)
    (tmp_path / "runs" / "empty").mkdir()
    assert [p.parent.name for p in newest_runs(tmp_path / "runs")] == ["car", "phone"]
    assert all(p.name.startswith("2026-12-20") for p in newest_runs(tmp_path / "runs"))


# --- make --------------------------------------------------------------------------


def test_make_writes_excel_friendly_sheets(tmp_path: Path) -> None:
    setup_runs(tmp_path)
    code, out, _ = run_main(["make"], tmp_path)
    assert code == 0
    assert "Comments : 98 (en 60, hinglish 35, hi 3)" in out
    assert "Note     : not enough comments in: hi" in out

    comments = tmp_path / "sheets" / "comments.csv"
    assert comments.read_bytes().startswith(b"\xef\xbb\xbf")  # the marker Excel needs
    rows = sheet_rows(comments)
    assert tuple(rows[0]) == COMMENT_SHEET_COLUMNS
    assert len(rows) == 99
    hindi = [r for r in rows[1:] if r[2] == "hi"]
    assert {r[1] for r in hindi} == {"Phone", "Car"}
    assert all(r[3].startswith("कैमरा बहुत अच्छा है") for r in hindi)
    assert all(r[4] == "" for r in rows[1:])  # labels start empty

    videos = sheet_rows(tmp_path / "sheets" / "videos.csv")
    assert len(videos) == 11
    first = dict(zip(videos[0], videos[1], strict=True))
    assert first["link"] == f"https://www.youtube.com/watch?v={COMPARISON_VIDEOS[0]}"
    assert (first["product"], first["title"]) == ("Phone", "Phone review")

    assert run_main(["make"], tmp_path)[1] == out  # same run files, same sample


def test_make_never_overwrites_labels_without_force(tmp_path: Path) -> None:
    setup_runs(tmp_path)
    run_main(["make"], tmp_path)
    fill(tmp_path / "sheets" / "comments.csv", "label", {1: "p"})
    code, _, err = run_main(["make"], tmp_path)
    assert code == 2
    assert "already has labels" in err
    assert sheet_rows(tmp_path / "sheets" / "comments.csv")[1][4] == "p"
    assert run_main(["make", "--force"], tmp_path)[0] == 0
    assert sheet_rows(tmp_path / "sheets" / "comments.csv")[1][4] == ""


def test_make_without_run_files_exits_2(tmp_path: Path) -> None:
    code, _, err = run_main(["make"], tmp_path)
    assert code == 2
    assert "no run files" in err


def test_old_sheets_are_purged(tmp_path: Path) -> None:
    sheets = tmp_path / "sheets"
    assert purge_old_sheets(sheets, NOW) is False
    setup_runs(tmp_path)
    run_main(["make"], tmp_path, now=NOW - timedelta(days=31))
    fill(sheets / "comments.csv", "label", {1: "p"})
    assert purge_old_sheets(sheets, NOW - timedelta(days=1)) is False
    assert purge_old_sheets(sheets, NOW) is True
    assert not sheets.exists()
    sheets.mkdir()
    (sheets / "comments.csv").write_text("x", encoding="utf-8")  # no record of its age
    assert purge_old_sheets(sheets, NOW) is True


def test_make_replaces_expired_labelled_sheets(tmp_path: Path) -> None:
    setup_runs(tmp_path)
    run_main(["make"], tmp_path, now=NOW - timedelta(days=40))
    fill(tmp_path / "sheets" / "comments.csv", "label", {1: "p"})
    assert run_main(["make"], tmp_path)[0] == 0  # the old sheet was purged first


# --- save --------------------------------------------------------------------------


def test_save_stores_ids_and_labels_only(tmp_path: Path) -> None:
    setup_runs(tmp_path)
    run_main(["make"], tmp_path)
    sheets = tmp_path / "sheets"
    fill(sheets / "comments.csv", "label", {1: "p", 2: " Negative ", 3: "n", 4: "s", 5: "-"})
    fill(sheets / "videos.csv", "overall", {1: "positive"})
    fill(sheets / "videos.csv", "topic_1", {1: "Battery  Life"})
    code, out, err = run_main(["save"], tmp_path)
    assert (code, err) == (0, "")
    assert "Comments : 5 of 98 labelled" in out
    assert "Videos   : 1 of 10 labelled" in out

    saved = sheet_rows(tmp_path / "labels" / "comments.csv")
    assert tuple(saved[0]) == COMMENT_LABEL_COLUMNS
    assert [r[4] for r in saved[1:]] == ["positive", "negative", "neutral", "skip", "negative"]
    assert not (tmp_path / "labels" / "comments.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    text = (tmp_path / "labels" / "comments.csv").read_text(encoding="utf-8")
    assert "camera" not in text and "कैमरा" not in text  # never any comment text
    videos = sheet_rows(tmp_path / "labels" / "videos.csv")
    assert tuple(videos[0]) == VIDEO_LABEL_COLUMNS
    assert videos[1] == [COMPARISON_VIDEOS[0], "Phone", "hi", "positive", "battery life", "", ""]
    assert "review" not in (tmp_path / "labels" / "videos.csv").read_text(encoding="utf-8")


def test_label_columns_hold_no_text() -> None:
    for column in (*COMMENT_LABEL_COLUMNS, *VIDEO_LABEL_COLUMNS):
        assert column not in ("comment", "text", "title", "description")


def test_save_lists_every_bad_row_and_saves_nothing(tmp_path: Path) -> None:
    setup_runs(tmp_path)
    run_main(["make"], tmp_path)
    fill(tmp_path / "sheets" / "comments.csv", "label", {1: "p", 3: "posative"})
    fill(tmp_path / "sheets" / "videos.csv", "overall", {2: "great"})
    code, _, err = run_main(["save"], tmp_path)
    assert code == 1
    assert "comments.csv row 4: 'posative' is not a label" in err
    assert "videos.csv row 3: 'great' is not a label" in err
    assert "fix the 2 row(s)" in err
    assert not (tmp_path / "labels").exists()


def test_save_accepts_semicolon_sheets(tmp_path: Path) -> None:
    setup_runs(tmp_path)
    run_main(["make"], tmp_path)
    fill(tmp_path / "sheets" / "comments.csv", "label", {1: "x"}, delimiter=";")
    code, out, _ = run_main(["save"], tmp_path)
    assert code == 0
    assert "Comments : 1 of 98 labelled" in out


def test_save_rejects_non_utf8_sheets(tmp_path: Path) -> None:
    setup_runs(tmp_path)
    run_main(["make"], tmp_path)
    (tmp_path / "sheets" / "comments.csv").write_bytes("n,label\n1,p\xe9\n".encode("cp1252"))
    code, _, err = run_main(["save"], tmp_path)
    assert code == 2
    assert "CSV UTF-8" in err


def test_save_needs_sheets_and_their_columns(tmp_path: Path) -> None:
    code, _, err = run_main(["save"], tmp_path)
    assert code == 2
    assert "goldset make" in err
    setup_runs(tmp_path)
    run_main(["make"], tmp_path)
    (tmp_path / "sheets" / "comments.csv").write_text("n,comment\n1,hi\n", encoding="utf-8")
    code, _, err = run_main(["save"], tmp_path)
    assert code == 2
    assert "missing column(s): label" in err


def test_read_sheet_trims_cells(tmp_path: Path) -> None:
    path = tmp_path / "s.csv"
    path.write_text(" a , b \n 1 , x \n", encoding="utf-8")
    assert read_sheet(path) == [{"a": "1", "b": "x"}]
