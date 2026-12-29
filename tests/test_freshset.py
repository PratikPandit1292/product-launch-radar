import csv
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from launch_radar.freshset import answer_key_ids, main
from launch_radar.goldset import COMMENT_LABEL_COLUMNS, COMMENT_SHEET_COLUMNS

NOW = datetime(2026, 12, 29, 10, 0, tzinfo=UTC)
TEXTS = {
    "en": "The camera is really good number",
    "hinglish": "camera mast hai bhai number",
    "hi": "कैमरा बहुत अच्छा है नंबर",
}


def write_run(runs_dir: Path, product: str, slug: str, counts: dict[str, int]) -> None:
    folder = runs_dir / slug
    folder.mkdir(parents=True, exist_ok=True)
    comments = [
        {"comment_id": f"{slug}-{lang}-{i:03d}", "video_id": "v1",
         "text": f"{TEXTS[lang]} {i}", "like_count": 0, "published_at": "2026-12-20T10:00:00Z"}
        for lang, n in counts.items() for i in range(n)
    ]
    run = {"summary": {"product": product}, "videos": [{
        "details": {"video_id": "v1", "title": "t", "description": ""},
        "comments": {"comments": comments},
    }]}
    (folder / "2026-12-01T00-00-00Z.json").write_text("{}", encoding="utf-8")  # older
    (folder / "2026-12-20T00-00-00Z.json").write_text(json.dumps(run), encoding="utf-8")


def setup(tmp_path: Path, key_ids: list[str] | None = None) -> None:
    write_run(tmp_path / "runs", "Phone X", "phone-x", {"en": 40, "hinglish": 20, "hi": 2})
    write_run(tmp_path / "runs", "Car Y", "car-y", {"en": 40, "hinglish": 20, "hi": 2})
    rows = ["comment_id,video_id,product,language,label"]
    rows += [f"{cid},v1,Phone X,en,neutral" for cid in (key_ids or [])]
    (tmp_path / "key.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def run(tmp_path: Path, *argv: str, now: datetime = NOW) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), runs_dir=tmp_path / "runs", answer_key=tmp_path / "key.csv",
                sheet_dir=tmp_path / "sheet", out_path=tmp_path / "fresh.csv",
                clock=lambda: now, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def sheet_rows(tmp_path: Path) -> list[dict[str, str]]:
    text = (tmp_path / "sheet" / "comments.csv").read_text(encoding="utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def label_sheet(tmp_path: Path, label_of: dict[int, str] | str) -> None:
    rows = sheet_rows(tmp_path)
    for i, row in enumerate(rows):
        row["label"] = label_of if isinstance(label_of, str) else label_of.get(i, "")
    with (tmp_path / "sheet" / "comments.csv").open("w", encoding="utf-8-sig",
                                                    newline="") as handle:
        writer = csv.DictWriter(handle, COMMENT_SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_make_picks_the_mix_and_leaves_out_the_answer_key(tmp_path: Path) -> None:
    key = [f"phone-x-en-{i:03d}" for i in range(40)]  # every English Phone X comment
    setup(tmp_path, key)
    code, out, _ = run(tmp_path, "make")
    assert code == 0
    assert "Comments : 60 (en 30, hinglish 27, hi 3), none from the answer key" in out
    rows = sheet_rows(tmp_path)
    assert list(rows[0]) == list(COMMENT_SHEET_COLUMNS)
    assert not {r["comment_id"] for r in rows} & set(key)
    assert all(r["label"] == "" for r in rows)
    english = [r for r in rows if r["language"] == "en"]
    assert {r["product"] for r in english} == {"Car Y"}  # Phone X's English are all used
    raw = (tmp_path / "sheet" / "comments.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and b"\r\n" in raw  # Excel-friendly


def test_make_is_repeatable_and_notes_a_short_language(tmp_path: Path) -> None:
    setup(tmp_path)
    run(tmp_path, "make")
    first = [r["comment_id"] for r in sheet_rows(tmp_path)]
    run(tmp_path, "make")
    assert [r["comment_id"] for r in sheet_rows(tmp_path)] == first
    (tmp_path / "runs" / "car-y").rename(tmp_path / "car-y-away")
    code, out, _ = run(tmp_path, "make")
    assert code == 0 and "not enough comments in: hinglish, hi" in out


def test_make_protects_labels_and_old_sheets_are_purged(tmp_path: Path) -> None:
    setup(tmp_path)
    run(tmp_path, "make")
    label_sheet(tmp_path, {0: "p"})
    code, _, err = run(tmp_path, "make")
    assert code == 2 and "already has labels" in err
    assert run(tmp_path, "make", "--force")[0] == 0
    label_sheet(tmp_path, {0: "p"})
    assert run(tmp_path, "make", now=NOW + timedelta(days=31))[0] == 0  # expired: purged


def test_usage_errors(tmp_path: Path) -> None:
    code, _, err = run(tmp_path, "make")
    assert code == 2 and "no run files" in err
    code, _, err = run(tmp_path, "save")
    assert code == 2 and "no fresh sheet" in err
    (tmp_path / "sheet").mkdir()
    (tmp_path / "sheet" / "comments.csv").write_text("n,comment\n1,x\n", encoding="utf-8")
    code, _, err = run(tmp_path, "save")
    assert code == 2 and "missing column(s): label, comment_id" in err
    (tmp_path / "sheet" / "comments.csv").write_text(
        ",".join(COMMENT_SHEET_COLUMNS) + "\n", encoding="utf-8")
    code, _, err = run(tmp_path, "save")
    assert code == 1 and "has no rows" in err


def test_save_needs_every_label_and_saves_nothing_otherwise(tmp_path: Path) -> None:
    setup(tmp_path)
    run(tmp_path, "make")
    label_sheet(tmp_path, {i: "p" for i in range(58)} | {58: "maybe"})
    code, _, err = run(tmp_path, "save")
    assert code == 1
    assert "row 60: 'maybe' is not a label" in err and "row 61: no label yet" in err
    assert not (tmp_path / "fresh.csv").exists()


def test_save_rejects_repeated_and_answer_key_rows(tmp_path: Path) -> None:
    setup(tmp_path)
    run(tmp_path, "make")
    label_sheet(tmp_path, "n")
    sheet = tmp_path / "sheet" / "comments.csv"
    lines = sheet.read_text(encoding="utf-8-sig").splitlines()
    sheet.write_text("\r\n".join([*lines, lines[1]]) + "\r\n", encoding="utf-8-sig")
    first_id = sheet_rows(tmp_path)[0]["comment_id"]
    (tmp_path / "key.csv").write_text(
        f"comment_id,video_id,product,language,label\n{first_id},v1,P,en,neutral\n",
        encoding="utf-8")
    code, _, err = run(tmp_path, "save")
    assert code == 1
    assert "row 2: already in the answer key" in err and "row 62: comment appears twice" in err


def test_save_stores_ids_and_labels_only(tmp_path: Path) -> None:
    setup(tmp_path)
    run(tmp_path, "make")
    label_sheet(tmp_path, {i: ("p" if i < 10 else "x" if i < 25 else "n") for i in range(60)})
    code, out, _ = run(tmp_path, "save")
    assert code == 0
    assert "Saved    : 60 comments" in out
    assert "Labels   : neutral 35, negative 15, positive 10" in out
    assert "Languages: en 30, hinglish 27, hi 3" in out
    with (tmp_path / "fresh.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == COMMENT_LABEL_COLUMNS  # never a text column
    assert len(rows) == 60 and rows[0]["label"] == "positive"
    assert answer_key_ids(tmp_path / "fresh.csv") == {r["comment_id"] for r in rows}
    assert answer_key_ids(tmp_path / "none.csv") == set()
