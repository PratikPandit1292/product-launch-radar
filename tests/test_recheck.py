import csv
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from launch_radar.evaluate import GoldComment
from launch_radar.goldset import COMMENT_SHEET_COLUMNS
from launch_radar.recheck import (
    SAVED_COLUMNS,
    find_predictions,
    first_labels,
    main,
    rescore,
)

NOW = datetime(2026, 12, 28, 10, 0, tzinfo=UTC)
# comment_id -> (language, first label, text)
KEY = {
    "a": ("en", "positive", "nice video bro"),
    "b": ("en", "neutral", "is the mileage good"),
    "c": ("hinglish", "negative", "camera bekaar hai yaar"),
    "d": ("hinglish", "positive", "mast phone hai bhai"),
    "e": ("en", "skip", "asdfgh qwerty"),
}


def setup(tmp_path: Path, key: dict[str, tuple[str, str, str]] = KEY,
          header_extra: str = "") -> None:
    lines = ["comment_id,video_id,product,language,label" + header_extra]
    for cid, (lang, label, _) in key.items():
        lines.append(f"{cid},v1,Phone X,{lang},{label}" + (f",{label}" if header_extra else ""))
    (tmp_path / "comments.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    folder = tmp_path / "runs" / "phone-x"
    folder.mkdir(parents=True)
    run = {
        "summary": {"product": "Phone X"},
        "videos": [{
            "details": {"video_id": "v1", "title": "t", "description": ""},
            "comments": {"comments": [
                {"comment_id": cid, "video_id": "v1", "text": text, "like_count": 0,
                 "published_at": "2026-12-20T10:00:00Z"}
                for cid, (_, _, text) in key.items()
            ]},
        }],
    }
    (folder / "2026-12-20T00-00-00Z.json").write_text(json.dumps(run), encoding="utf-8")


def write_predictions(tmp_path: Path, name: str, answers: dict[str, str]) -> Path:
    folder = tmp_path / "eval" / name
    folder.mkdir(parents=True)
    path = folder / "predictions.csv"
    rows = ["comment_id,product,language,answer_key,main"]
    rows += [f"{cid},Phone X,en,x,{answer}" for cid, answer in answers.items()]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def run(tmp_path: Path, *argv: str, now: datetime = NOW) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        labels_path=tmp_path / "comments.csv",
        runs_dir=tmp_path / "runs",
        sheet_dir=tmp_path / "sheet",
        eval_dir=tmp_path / "eval",
        clock=lambda: now,
        out=out,
        err=err,
    )
    return code, out.getvalue(), err.getvalue()


def test_make_reads_refreshed_files_when_the_runs_are_gone(tmp_path: Path) -> None:
    setup(tmp_path)
    source = next((tmp_path / "runs").glob("*/*.json"))
    record = json.loads(source.read_text(encoding="utf-8"))
    source.unlink()
    code, _, err = run(tmp_path, "make")
    assert code == 2 and "python -m launch_radar.refresh" in err
    folder = tmp_path / "eval" / "refresh" / "phone-x"
    folder.mkdir(parents=True)
    for name, days in (("old", 31), ("new", 1)):
        record["summary"]["started_at"] = (NOW - timedelta(days=days)).isoformat()
        (folder / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
    code, _, _ = run(tmp_path, "make")
    assert code == 0 and len(sheet_rows(tmp_path)) == len(KEY)
    assert [p.name for p in folder.iterdir()] == ["new.json"]  # 30-day deletion (NFR-07)


def sheet_rows(tmp_path: Path) -> list[dict[str, str]]:
    text = (tmp_path / "sheet" / "comments.csv").read_text(encoding="utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def label_sheet(tmp_path: Path, labels: dict[str, str]) -> None:
    rows = sheet_rows(tmp_path)
    for row in rows:
        row["label"] = labels.get(row["comment_id"], "")
    with (tmp_path / "sheet" / "comments.csv").open("w", encoding="utf-8-sig",
                                                    newline="") as handle:
        writer = csv.DictWriter(handle, COMMENT_SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def saved(tmp_path: Path) -> list[dict[str, str]]:
    with (tmp_path / "comments.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# --- make --------------------------------------------------------------------------


def test_make_writes_every_comment_blind_in_a_new_order(tmp_path: Path) -> None:
    setup(tmp_path)
    code, out, _ = run(tmp_path, "make")
    assert code == 0 and "5 to re-check" in out
    rows = sheet_rows(tmp_path)
    assert list(rows[0]) == list(COMMENT_SHEET_COLUMNS)
    assert sorted(r["comment_id"] for r in rows) == sorted(KEY)
    assert all(r["label"] == "" for r in rows)  # no first label, no AI answer
    assert [r["n"] for r in rows] == ["1", "2", "3", "4", "5"]
    assert {r["comment_id"]: r["comment"] for r in rows}["c"] == "camera bekaar hai yaar"
    assert [r["comment_id"] for r in rows] != list(KEY)  # not the answer-key order
    raw = (tmp_path / "sheet" / "comments.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and b"\r\n" in raw  # Excel-friendly


def test_make_reports_missing_text_and_refuses_to_overwrite_labels(tmp_path: Path) -> None:
    setup(tmp_path)
    lines = (tmp_path / "comments.csv").read_text(encoding="utf-8")
    (tmp_path / "comments.csv").write_text(lines + "gone,v9,Phone X,en,neutral\n",
                                           encoding="utf-8")
    code, out, _ = run(tmp_path, "make")
    assert code == 0 and "1 not found in the run files" in out
    label_sheet(tmp_path, {"a": "n"})
    code, _, err = run(tmp_path, "make")
    assert code == 2 and "already has labels" in err
    code, _, _ = run(tmp_path, "make", "--force")
    assert code == 0 and all(r["label"] == "" for r in sheet_rows(tmp_path))
    label_sheet(tmp_path, {"a": "n", "b": "n", "c": "x", "d": "p", "e": "s"})
    code, out, _ = run(tmp_path, "save")
    assert code == 0 and "Kept as is : 1" in out
    assert saved(tmp_path)[-1]["label"] == saved(tmp_path)[-1]["first_label"] == "neutral"


def test_make_usage_errors_and_purge(tmp_path: Path) -> None:
    code, _, err = run(tmp_path, "make")
    assert code == 2 and "no answer key" in err
    setup(tmp_path)
    code, _, err = run(tmp_path, "save")
    assert code == 2 and "no re-check sheet" in err
    (tmp_path / "sheet").mkdir()
    (tmp_path / "sheet" / "comments.csv").write_text("n,comment\n1,x\n", encoding="utf-8")
    code, _, err = run(tmp_path, "save")
    assert code == 2 and "missing column(s): label, comment_id" in err
    (tmp_path / "sheet" / "comments.csv").unlink()
    run(tmp_path, "make")
    label_sheet(tmp_path, {"a": "n"})
    code, _, _ = run(tmp_path, "make", now=NOW + timedelta(days=31))
    assert code == 0  # the old labelled sheet expired and was deleted (NFR-07)
    (tmp_path / "runs" / "phone-x" / "2026-12-20T00-00-00Z.json").unlink()
    code, _, err = run(tmp_path, "make", "--force")
    assert code == 2 and "none of the answer key's comments" in err


# --- save --------------------------------------------------------------------------


def test_save_needs_every_row_with_a_valid_label(tmp_path: Path) -> None:
    setup(tmp_path)
    run(tmp_path, "make")
    before = (tmp_path / "comments.csv").read_text(encoding="utf-8")
    label_sheet(tmp_path, {"a": "n", "b": "maybe", "c": "x", "d": "p"})
    code, _, err = run(tmp_path, "save")
    assert code == 1
    assert "'maybe' is not a label" in err and "no label yet" in err
    assert "Nothing saved: fix the 2 row(s)" in err
    assert (tmp_path / "comments.csv").read_text(encoding="utf-8") == before


def test_save_rejects_unknown_or_repeated_comments(tmp_path: Path) -> None:
    setup(tmp_path)
    run(tmp_path, "make")
    sheet = tmp_path / "sheet" / "comments.csv"
    text = sheet.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    sheet.write_text("\r\n".join([*lines, lines[1], "9,Phone X,en,x,p,zzz,v1"]) + "\r\n",
                     encoding="utf-8-sig")
    code, _, err = run(tmp_path, "save")
    assert code == 1
    assert "appears twice" in err and "not in the answer key" in err


def test_save_keeps_first_labels_and_counts_changes(tmp_path: Path) -> None:
    setup(tmp_path)
    run(tmp_path, "make")
    label_sheet(tmp_path, {"a": "n", "b": "n", "c": "x", "d": "p", "e": "x"})
    code, out, _ = run(tmp_path, "save")
    assert code == 0
    assert "Re-checked : 5" in out
    assert "Same       : 3 (60% agreement with your first pass)" in out
    assert "Changed    : 2  positive->neutral 1, skip->negative 1" in out
    assert "no accuracy run with AI answers" in out
    rows = saved(tmp_path)
    assert tuple(rows[0]) == SAVED_COLUMNS  # never a text column
    assert [(r["comment_id"], r["label"], r["first_label"]) for r in rows] == [
        ("a", "neutral", "positive"), ("b", "neutral", "neutral"),
        ("c", "negative", "negative"), ("d", "positive", "positive"),
        ("e", "negative", "skip"),
    ]
    # Saving a second re-check never overwrites the original labels.
    run(tmp_path, "make", "--force")
    label_sheet(tmp_path, {"a": "p", "b": "n", "c": "x", "d": "p", "e": "s"})
    code, out, _ = run(tmp_path, "save")
    assert code == 0 and "Same       : 5" in out
    assert [r["first_label"] for r in saved(tmp_path)] == [
        "positive", "neutral", "negative", "positive", "skip"
    ]


def test_save_rescores_the_last_run_with_answers(tmp_path: Path) -> None:
    setup(tmp_path)
    write_predictions(tmp_path, "accuracy-20261227T000000Z",
                      {"a": "neutral", "b": "neutral", "c": "neutral", "d": "positive"})
    write_predictions(tmp_path, "accuracy-20261228T000000Z", {"a": "", "b": ""})  # key failed
    run(tmp_path, "make")
    label_sheet(tmp_path, {"a": "n", "b": "n", "c": "x", "d": "p", "e": "x"})
    code, out, _ = run(tmp_path, "save")
    assert code == 0
    assert "Re-score of accuracy-20261227T000000Z" in out
    assert "overall  : 50% (15-85%, 4 comments) -> 75% (30-95%, 4 comments)" in out
    assert "Hindi    : 50% (9-91%, 2 comments) -> 50% (9-91%, 2 comments)" in out
    assert "1 labelled comment(s) have no AI answer" in out  # e: skip -> negative


# --- helpers -----------------------------------------------------------------------


def test_first_labels_prefer_the_saved_original(tmp_path: Path) -> None:
    setup(tmp_path, header_extra=",first_label")
    path = tmp_path / "comments.csv"
    path.write_text(path.read_text(encoding="utf-8").replace(",positive,positive",
                                                             ",neutral,positive", 1),
                    encoding="utf-8")
    assert first_labels(path)["a"] == "positive"


def test_find_predictions_skips_runs_without_answers(tmp_path: Path) -> None:
    assert find_predictions(tmp_path / "eval") is None
    good = write_predictions(tmp_path, "accuracy-20261227T000000Z", {"a": "neutral"})
    write_predictions(tmp_path, "accuracy-20261228T000000Z", {"a": ""})
    (tmp_path / "eval" / "accuracy-20261229T000000Z").mkdir()  # no file
    assert find_predictions(tmp_path / "eval") == good


def test_rescore_leaves_out_skips_and_counts_missing_answers(tmp_path: Path) -> None:
    path = write_predictions(tmp_path, "accuracy-20261227T000000Z",
                             {"a": "neutral", "b": "positive", "c": ""})
    gold = [GoldComment("a", "v", "P", "en", "neutral"),
            GoldComment("b", "v", "P", "hi", "skip"),
            GoldComment("c", "v", "P", "hinglish", "negative")]
    r = rescore(path, gold, {"a": "positive", "b": "positive", "c": "skip"})
    assert (r.before.n, r.before.correct) == (2, 1)  # a (wrong), b (right)
    assert (r.after.n, r.after.correct) == (1, 1)  # a only: b is skip, c has no answer
    assert (r.before_hindi.n, r.after_hindi.n) == (1, 0)
    assert r.no_answer == 1
