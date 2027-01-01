import csv
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from launch_radar.comments import CommentClassifier
from launch_radar.config import Settings
from launch_radar.evaluate import (
    CandidateResult,
    GoldComment,
    GoldItem,
    UsageError,
    find_texts,
    label_gold,
    load_gold,
    main,
    nfr10,
    purge_old_refreshes,
    render_mistakes,
    render_report,
    score,
    verdict,
    wilson,
)
from launch_radar.extract import ProviderChoice
from launch_radar.llm import (
    LLMClient,
    LLMReply,
    LLMRequestError,
    ProviderExhaustedError,
    Turn,
)

NOW = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)
LINE = re.compile(r"^(\d+)\. (.*)$", re.MULTILINE)


def by_words(text: str) -> str:
    """The fake model's rule: 'good' -> positive, 'bad' -> negative, else neutral."""
    if "good" in text:
        return "positive"
    return "negative" if "bad" in text else "neutral"


class FakeLLM:
    """Labels each numbered comment with `rule`; a script item replaces one whole answer
    (a string is sent as is, an exception is raised)."""

    def __init__(self, name: str, *script: str | Exception,
                 rule: Any = by_words) -> None:
        self.name = name
        self.script = list(script)
        self.rule = rule
        self.prompts: list[str] = []
        self.systems: list[str] = []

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
        self.prompts.append(turns[0].text)
        self.systems.append(system)
        item = self.script.pop(0) if self.script else None
        if isinstance(item, Exception):
            raise item
        if item is None:
            item = json.dumps(
                {"items": [{"n": int(n), "sentiment": self.rule(text), "aspects": []}
                           for n, text in LINE.findall(turns[0].text)]}
            )
        return LLMReply(item, self.name, self.model, 100, 50, 0.4)


def classifier(client: FakeLLM) -> CommentClassifier:
    return CommentClassifier(client, sleep=lambda s: None, jitter=lambda: 0.0)


def gold(cid: str, label: str, language: str = "en", product: str = "Phone X") -> GoldComment:
    return GoldComment(cid, "v1", product, language, label)


def item(cid: str, label: str, text: str, language: str = "en",
         product: str = "Phone X") -> GoldItem:
    return GoldItem(gold(cid, label, language, product), text)


def result(predictions: dict[str, str], asked: int | None = None,
           role: str = "main") -> CandidateResult:
    return CandidateResult(role, f"{role} model", len(predictions) if asked is None else asked,
                           predictions, [], "", 1, 2.0)


# --- scores ------------------------------------------------------------------------


def test_wilson_range() -> None:
    assert wilson(0, 0) == (0.0, 0.0)
    low, high = wilson(80, 100)
    assert low == pytest.approx(0.711, abs=0.001)
    assert high == pytest.approx(0.867, abs=0.001)
    low, high = wilson(10, 10)
    assert high == 1.0
    assert low == pytest.approx(0.722, abs=0.001)


def test_score_counts_per_label_and_confusion() -> None:
    pairs = [
        ("positive", "positive"), ("positive", "positive"), ("positive", "neutral"),
        ("neutral", "neutral"), ("negative", "neutral"), ("negative", "negative"),
    ]
    s = score(pairs)
    assert (s.n, s.correct) == (6, 4)
    assert s.accuracy == pytest.approx(4 / 6)
    assert s.confusion["positive"] == {"positive": 2, "neutral": 1, "negative": 0}
    assert s.confusion["negative"]["neutral"] == 1
    neutral = s.per_class["neutral"]
    assert (neutral.in_key, neutral.predicted) == (1, 3)
    assert neutral.precision == pytest.approx(1 / 3)
    assert neutral.recall == 1.0
    assert neutral.f1 == pytest.approx(0.5)
    assert s.per_class["positive"].f1 == pytest.approx(0.8)
    assert s.per_class["negative"].f1 == pytest.approx(2 / 3)
    assert s.macro_f1 == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)


def test_score_macro_f1_ignores_unused_labels_and_empty_input() -> None:
    s = score([("positive", "positive"), ("neutral", "neutral")])
    assert s.macro_f1 == 1.0
    assert s.per_class["negative"].f1 == 0.0
    empty = score([])
    assert (empty.n, empty.accuracy, empty.macro_f1, empty.low, empty.high) == (0, 0, 0, 0, 0)


def test_verdict_and_nfr10() -> None:
    passing = score([("positive", "positive")] * 9 + [("positive", "neutral")])  # 90%
    close = score([("positive", "positive")] * 15 + [("positive", "neutral")] * 5)  # 75%
    failing = score([("positive", "positive")] * 20 + [("positive", "neutral")] * 80)  # 20%
    assert verdict(passing, 0.8, complete=True) == "pass"
    assert verdict(close, 0.8, complete=True) == "borderline"
    assert verdict(failing, 0.8, complete=True) == "fail"
    assert verdict(passing, 0.8, complete=False) == "incomplete"
    assert nfr10("pass", "pass") == "met"
    assert nfr10("pass", "borderline").startswith("met, but close")
    assert nfr10("borderline", "fail") == "not met"
    assert nfr10("pass", "incomplete").startswith("unknown")


# --- the answer key ----------------------------------------------------------------


def write_gold(path: Path, rows: list[list[str]],
               header: str = "comment_id,video_id,product,language,label") -> Path:
    path.write_text(header + "\n" + "".join(",".join(r) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def test_load_gold_reads_rows_in_order(tmp_path: Path) -> None:
    path = write_gold(tmp_path / "c.csv", [["b", "v", "Phone X", "hinglish", "negative"],
                                           ["a", "v", "Phone X", "en", "skip"]])
    assert load_gold(path) == [GoldComment("b", "v", "Phone X", "hinglish", "negative"),
                               GoldComment("a", "v", "Phone X", "en", "skip")]


@pytest.mark.parametrize(
    ("rows", "header", "message"),
    [
        ([["a", "v", "P", "en", "great"]], None, "not a label"),
        ([["a", "v", "P", "en", "positive"], ["a", "v", "P", "en", "neutral"]], None,
         "repeated comment_id"),
        ([["a", "v", "P", "en"]], "comment_id,video_id,product,language", "missing column"),
        ([], None, "has no labels"),
    ],
)
def test_load_gold_rejects_bad_files(
    tmp_path: Path, rows: list[list[str]], header: str | None, message: str
) -> None:
    path = (write_gold(tmp_path / "c.csv", rows, header) if header
            else write_gold(tmp_path / "c.csv", rows))
    with pytest.raises(UsageError, match=message):
        load_gold(path)
    with pytest.raises(UsageError, match="no answer key"):
        load_gold(tmp_path / "missing.csv")


def write_run(runs_dir: Path, slug: str, name: str, comments: dict[str, str]) -> None:
    folder = runs_dir / slug
    folder.mkdir(parents=True, exist_ok=True)
    run = {
        "summary": {"product": "Phone X"},
        "videos": [{
            "details": {"video_id": "v1", "title": "t", "description": ""},
            "comments": {"comments": [
                {"comment_id": cid, "video_id": "v1", "text": text, "like_count": 0,
                 "published_at": "2026-12-20T10:00:00Z"}
                for cid, text in comments.items()
            ]},
        }],
    }
    (folder / name).write_text(json.dumps(run), encoding="utf-8")


def test_find_texts_uses_newest_run_then_older_ones(tmp_path: Path) -> None:
    write_run(tmp_path, "phone-x", "2026-12-01T00-00-00Z.json",
              {"a": "old text for a", "b": "only the old run has b &amp; this"})
    write_run(tmp_path, "phone-x", "2026-12-20T00-00-00Z.json", {"a": "new text for a"})
    (tmp_path / "phone-x" / "2026-12-10T00-00-00Z.json").write_text("{", encoding="utf-8")
    key = [gold("a", "neutral"), gold("b", "positive"), gold("c", "negative")]
    found, missing = find_texts(key, tmp_path)
    assert [(i.gold.comment_id, i.text) for i in found] == [
        ("a", "new text for a"), ("b", "only the old run has b & this")  # prepared text
    ]
    assert missing == [key[2]]
    assert find_texts(key, tmp_path / "nothing") == ([], key)
    found, missing = find_texts(key[:1], tmp_path)  # all in the newest: older not read
    assert [i.text for i in found] == ["new text for a"] and missing == []


def test_find_texts_reads_refreshed_files_without_dropping_any(tmp_path: Path) -> None:
    same = "this is the very same long message pasted here again and again"
    texts = {"a": same, "b": same, "c": "отличный телефон", "d": "ok &amp; fine"}
    runs, refreshed = tmp_path / "runs", tmp_path / "refresh"
    write_run(runs, "phone-x", "2027-02-01T00-00-00Z.json", texts)
    key = [gold(cid, "neutral") for cid in texts]
    # As a run file, one copy is merged away and the third language is dropped.
    assert [g.comment_id for g in find_texts(key, runs)[1]] == ["b", "c"]
    write_run(refreshed, "phone-x", "2027-01-01T00-00-00Z.json", texts)
    found, missing = find_texts(key, runs, refreshed)
    assert missing == []
    assert [i.text for i in found] == [same, same, "отличный телефон", "ok & fine"]


def test_find_texts_takes_the_newest_file_of_either_folder(tmp_path: Path) -> None:
    runs, refreshed = tmp_path / "runs", tmp_path / "refresh"
    write_run(runs, "phone-x", "2026-12-20T00-00-00Z.json", {"a": "one", "b": "one"})
    write_run(refreshed, "phone-x", "2027-01-05T00-00-00Z.json", {"a": "two", "b": "two"})
    write_run(runs, "phone-x", "2027-01-09T00-00-00Z.json", {"a": "three"})
    (refreshed / "phone-x" / "2027-01-10T00-00-00Z.json").write_text("{}", encoding="utf-8")
    found, _ = find_texts([gold("a", "neutral"), gold("b", "neutral")], runs, refreshed)
    assert [i.text for i in found] == ["three", "two"]


def test_purge_old_refreshes(tmp_path: Path) -> None:
    folder = tmp_path / "phone-x"
    folder.mkdir()
    for name, started in {"old": "2026-11-26T09:00:00+00:00", "kept": "2026-11-28T00:00:00+00:00",
                          "no-zone": "2026-12-20T00:00:00"}.items():
        (folder / f"{name}.json").write_text(
            json.dumps({"summary": {"started_at": started}}), encoding="utf-8")
    (folder / "broken.json").write_text("{", encoding="utf-8")
    (folder / "half.json.tmp").write_text("{}", encoding="utf-8")
    assert purge_old_refreshes(tmp_path, NOW) == 4
    assert [p.name for p in folder.iterdir()] == ["kept.json"]
    assert purge_old_refreshes(tmp_path / "nothing", NOW) == 0


# --- asking a candidate ------------------------------------------------------------


def items_two_products() -> list[GoldItem]:
    return [
        item("a1", "positive", "good phone"),
        item("a2", "negative", "bad phone"),
        item("a3", "neutral", "when is it coming"),
        item("b1", "positive", "good car", product="Car Y"),
        item("b2", "negative", "nothing special", product="Car Y"),
    ]


def test_label_gold_batches_per_product_with_name_but_no_title() -> None:
    client = FakeLLM("gemini")
    lines: list[str] = []
    r = label_gold(classifier(client), items_two_products(), role="main", name="m",
                   batch_size=2, timer=lambda: 0.0, progress=lines.append)
    assert r.predictions == {"a1": "positive", "a2": "negative", "a3": "neutral",
                             "b1": "positive", "b2": "neutral"}
    assert r.complete and r.calls == 3 and not r.errors
    assert client.prompts[0].startswith("Product: Car Y\n")  # products in name order
    assert "Comments under the video" not in client.prompts[0]
    assert [p.count("\n1. ") for p in client.prompts] == [1, 1, 1]
    assert lines[0] == "main: Car Y batch 1 (2 comments): done in 1 call(s)"


def test_label_gold_failed_batch_goes_on_and_used_up_limit_stops() -> None:
    client = FakeLLM("groq", LLMRequestError("refused"), ProviderExhaustedError("daily limit"))
    r = label_gold(classifier(client), items_two_products(), role="backup", name="b",
                   batch_size=2, timer=lambda: 0.0)
    assert r.predictions == {}
    assert not r.complete
    assert r.stopped == "daily limit"
    assert len(client.prompts) == 2  # nothing sent after the limit was used up
    assert r.errors[0] == "backup: Car Y batch 1 (2 comments): refused"


# --- writing -----------------------------------------------------------------------


def test_report_holds_numbers_only_and_mistakes_hold_text() -> None:
    items = [
        item("a", "positive", "SECRET good text | with pipe"),
        item("b", "negative", "SECRET bad\ntext", language="hinglish"),
        item("c", "neutral", "SECRET plain text", language="hi"),
    ]
    key = [i.gold for i in items] + [gold("s", "skip")]
    main_result = result({"a": "positive", "b": "negative", "c": "neutral"})
    backup_result = result({"a": "neutral", "b": "negative"}, asked=3, role="backup")
    report = render_report(items, key, [gold("m", "neutral")],
                           [main_result, backup_result], NOW)
    assert "SECRET" not in report
    assert "4 comments, 1 marked skip, 3 scored (1 English, 2 Hindi)" in report
    assert "1 not found in the run files" in report
    assert "| main: main model | 3 of 3 | 100% (44–100%) pass | 100% (34–100%) pass | met |" \
        in report
    assert "| backup: backup model | 2 of 3 |" in report and "unknown" in report
    assert "same label to 1 of 2 comments" in report
    assert "| Hindi in Devanagari | 1 | 1 | 100% |" in report

    mistakes = render_mistakes(items, [main_result, backup_result])
    assert "| 1 | Phone X | en | positive | positive | **neutral** | " \
           "SECRET good text \\| with pipe |" in mistakes
    assert "| 3 | Phone X | hi | neutral | neutral | **(none)** | SECRET plain text |" \
        in mistakes
    assert "2 of 3 comments shown" in mistakes


# --- command line ------------------------------------------------------------------


def setup_files(tmp_path: Path) -> tuple[Path, Path]:
    write_run(tmp_path / "runs", "phone-x", "2026-12-20T00-00-00Z.json", {
        "a": "good camera", "b": "bad battery yaar", "c": "price kya hai bhai",
        "d": "ok", "s": "some spam",
    })
    labels = write_gold(tmp_path / "comments.csv", [
        ["a", "v1", "Phone X", "en", "positive"],
        ["b", "v1", "Phone X", "hinglish", "negative"],
        ["c", "v1", "Phone X", "hinglish", "negative"],
        ["s", "v1", "Phone X", "en", "skip"],
    ])
    return labels, tmp_path / "eval"


def run_main(tmp_path: Path, *extra: str, settings: Settings | None = None,
             clients: dict[str, FakeLLM] | None = None) -> tuple[int, list[str]]:
    labels, out_dir = setup_files(tmp_path)
    made = clients if clients is not None else {}

    def factory(choice: ProviderChoice, settings: Settings) -> LLMClient:
        return made.setdefault(choice.provider, FakeLLM(choice.provider))

    lines: list[str] = []
    code = main(
        ["--labels", str(labels), "--runs", str(tmp_path / "runs"), "--out", str(out_dir),
         *extra],
        settings=settings or Settings(gemini_api_key="g", groq_api_key="q"),
        client_factory=factory,
        sleep=lambda s: None,
        timer=lambda: 0.0,
        clock=lambda: NOW,
        out=lines.append,
    )
    return code, lines


def test_main_scores_both_candidates_and_writes_three_files(tmp_path: Path) -> None:
    clients: dict[str, FakeLLM] = {}
    old = tmp_path / "eval" / "accuracy-20261101T000000Z"
    old.mkdir(parents=True)
    other = tmp_path / "eval" / "compare-20261101T000000Z"
    other.mkdir()
    code, lines = run_main(tmp_path, clients=clients)
    assert code == 0
    assert sorted(clients) == ["gemini", "groq"]
    assert "Answer key: 4 comments (1 skip), 3 to score" in lines
    assert not old.exists() and other.exists()  # only accuracy folders are purged here
    assert "main: overall 67% (borderline), Hindi 50% (borderline) -> NFR-10 met, but " \
           "close: needs more labels to be sure" in lines
    folder = tmp_path / "eval" / "accuracy-20261227T100000Z"
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert "battery" not in report and "| main: gemini gemini-3.5-flash-lite, thinking low |" \
        in report
    assert "price kya hai bhai" in (folder / "mistakes.md").read_text(encoding="utf-8")
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["comment_id", "product", "language", "answer_key", "main", "backup"]
    assert rows[3] == ["c", "Phone X", "hinglish", "negative", "neutral", "neutral"]


def test_main_only_one_provider_and_its_key(tmp_path: Path) -> None:
    clients: dict[str, FakeLLM] = {}
    code, lines = run_main(tmp_path, "--only", "backup", clients=clients,
                       settings=Settings(groq_api_key="q"))
    assert code == 0 and list(clients) == ["groq"]
    assert "--- backup: groq openai/gpt-oss-120b, reasoning low, prompt c1 ---" in lines


def test_main_scores_from_refreshed_files_when_the_runs_are_gone(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    run_main(tmp_path, "--only", "main")
    for path in runs.glob("*/*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        record["summary"]["started_at"] = NOW.isoformat()
        folder = tmp_path / "eval" / "refresh" / path.parent.name
        folder.mkdir(parents=True)
        (folder / path.name).write_text(json.dumps(record), encoding="utf-8")
    code, lines = run_main(tmp_path, "--only", "main", "--runs", str(tmp_path / "empty"))
    assert code == 0 and "Answer key: 4 comments (1 skip), 3 to score" in lines


def test_main_usage_errors(tmp_path: Path) -> None:
    code, lines = run_main(tmp_path, settings=Settings(groq_api_key="q"))
    assert code == 2 and lines == ["Missing in .env: GEMINI_API_KEY (or use --only)"]
    code, lines = run_main(tmp_path, "--labels", str(tmp_path / "none.csv"))
    assert code == 2 and lines[0].startswith("Error: no answer key")
    code, lines = run_main(tmp_path, "--runs", str(tmp_path / "empty"))
    assert code == 2 and lines[-1].startswith("Error: none of the answer key's comments")
    assert lines[-1].endswith("python -m launch_radar.refresh")
    assert "Note: 3 comment(s) not found" in lines[-2]
    code, lines = run_main(tmp_path, "--batch-size", "0")
    assert code == 2


def test_main_exits_1_when_nothing_was_labelled(tmp_path: Path) -> None:
    clients = {"gemini": FakeLLM("gemini", ProviderExhaustedError("used up")),
               "groq": FakeLLM("groq", LLMRequestError("refused"))}
    code, lines = run_main(tmp_path, clients=clients)
    assert code == 1
    assert any("NFR-10 unknown" in line for line in lines)


def test_main_uses_the_chosen_comment_prompt(tmp_path: Path) -> None:
    clients: dict[str, FakeLLM] = {}
    code, lines = run_main(tmp_path, "--only", "main", "--prompt", "c2", clients=clients)
    assert code == 0
    assert "--- main: gemini gemini-3.5-flash-lite, thinking low, prompt c2 ---" in lines
    assert all("Deciding the sentiment" in system for system in clients["gemini"].systems)
    report = (tmp_path / "eval" / "accuracy-20261227T100000Z" / "report.md").read_text(
        encoding="utf-8")
    assert "comment prompt `c2`" in report


def test_main_default_prompt_is_c1_and_unknown_prompt_is_rejected(tmp_path: Path) -> None:
    clients: dict[str, FakeLLM] = {}
    code, _ = run_main(tmp_path, "--only", "main", clients=clients)
    assert code == 0
    assert not any("Deciding the sentiment" in system for system in clients["gemini"].systems)
    with pytest.raises(SystemExit) as stopped:
        run_main(tmp_path / "other", "--prompt", "c9")
    assert stopped.value.code == 2
