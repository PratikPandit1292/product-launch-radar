import _thread
import json
import re
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine

from launch_radar.config import Settings
from launch_radar.db import DatabaseError
from launch_radar.db.store import Store
from launch_radar.extract import (
    BACKUP,
    MAIN,
    ExtractionRunner,
    ExtractionStore,
    FailoverExtractor,
    PieceOutcome,
    RunVideos,
    VideoSource,
    available_providers,
    combine,
    default_runner,
    finished_videos,
    load_run_videos,
    make_client,
    overall_verdict,
    purge_old_extractions,
    run_file_path,
    run_videos_from_record,
    video_status,
)
from launch_radar.extraction import Aspect, Claim, RedFlag, VideoExtraction
from launch_radar.gemini_client import GeminiClient
from launch_radar.groq_client import GroqClient
from launch_radar.llm import (
    Extractor,
    LLMReply,
    LLMRequestError,
    ProviderAuthError,
    ProviderExhaustedError,
    ProviderUnavailableError,
    Turn,
)
from launch_radar.parallel import LLM_WORKERS
from launch_radar.preprocess import chunk_text
from launch_radar.prompts import PROMPT_VERSION

NOW = datetime(2026, 12, 25, 10, 0, tzinfo=UTC)
REAL = "camera is really great"  # appears in every piece of every test transcript
FAKE = "battery explodes every single day"  # appears nowhere


def answer(overall: str = "positive", fake: bool = False) -> str:
    aspects = [{"name": "camera", "sentiment": "positive", "evidence": REAL}]
    if fake:
        aspects.append({"name": "battery", "sentiment": "negative", "evidence": FAKE})
    return json.dumps({"overall_sentiment": overall, "aspects": aspects})


GOOD = answer()
BAD = json.dumps({"overall_sentiment": "great"})


def transcript(words: int) -> str:
    """Filler words with the REAL phrase as its own sentence every 50 words."""
    out: list[str] = []
    for i in range(words // 50):
        out.append(" ".join(f"w{i}x{j}" for j in range(46)) + f". {REAL.capitalize()}.")
    return " ".join(out)


LONG = transcript(3000)
PARTS = len(chunk_text(LONG))


class FakeLLM:
    """Plays back a script (a string is a reply, an exception is raised), then `default`."""

    def __init__(self, name: str, *script: str | Exception, default: str = GOOD) -> None:
        self.name = name
        self.script = list(script)
        self.default = default
        self.calls = 0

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
        self.calls += 1
        item = self.script.pop(0) if self.script else self.default
        if isinstance(item, Exception):
            raise item
        return LLMReply(item, self.name, self.model, 100, 20, 0.5)


class FakeStore:
    """Keeps in memory what the database would."""

    def __init__(self, *, fail_on: str = "", purged: dict[str, int] | None = None) -> None:
        self.records: dict[str, dict[str, Any]] = {}
        self.fail_on = fail_on  # saving this video raises
        self.purged = purged or {}
        self.purged_at: list[datetime] = []
        self.loads = 0
        self.saved = threading.Event()  # set by the first save

    def load_extractions(self, product: str) -> list[dict[str, Any]]:
        self.loads += 1
        return list(self.records.values())

    def save_video_extraction(self, record: dict[str, Any]) -> None:
        if record["video_id"] == self.fail_on:
            raise DatabaseError("cannot connect")
        self.records[record["video_id"]] = record
        self.saved.set()

    def purge(self, now: datetime) -> dict[str, int]:
        self.purged_at.append(now)
        return self.purged


def extractor(client: FakeLLM) -> tuple[str, Extractor]:
    quiet = Extractor(client, sleep=lambda s: None, jitter=lambda: 0.0, clock=lambda: NOW)
    return client.name, quiet


def source(video_id: str = "vid00000001", text: str = LONG) -> VideoSource:
    return VideoSource(video_id, "SOME TITLE", "en", "auto", text)


def videos(*sources: VideoSource) -> RunVideos:
    return RunVideos("Phone X", Path("data/runs/phone-x/run.json"), list(sources), 2, 1)


def runner(
    tmp_path: Path,
    *clients: FakeLLM,
    lines: list[str] | None = None,
    store: ExtractionStore | None = None,
    workers: int = 1,  # scripted answers are used in call order
) -> ExtractionRunner:
    log = lines if lines is not None else []
    return ExtractionRunner(
        [extractor(c) for c in clients],
        store=store or FakeStore(),
        old_files=tmp_path / "ex",
        clock=lambda: NOW,
        timer=lambda: 0.0,
        progress=log.append,
        workers=workers,
    )


def saved(store: FakeStore, video_id: str = "vid00000001") -> dict[str, Any]:
    return store.records[video_id]


def unavailable() -> list[str | Exception]:
    return [ProviderUnavailableError("gemini: server problem (HTTP 503)")] * 4


# --- providers ---------------------------------------------------------------------


def test_providers_follow_adr_0004_and_skip_missing_keys() -> None:
    assert (MAIN.provider, MAIN.model, MAIN.thinking_level) == (
        "gemini", "gemini-3.5-flash-lite", "low"
    )
    assert (BACKUP.provider, BACKUP.model) == ("groq", "openai/gpt-oss-120b")
    both = Settings(gemini_api_key="g", groq_api_key="q")
    assert available_providers(both) == [MAIN, BACKUP]
    assert available_providers(Settings(groq_api_key="q")) == [BACKUP]
    assert available_providers(Settings()) == []
    assert isinstance(make_client(MAIN, both), GeminiClient)
    assert isinstance(make_client(BACKUP, both), GroqClient)


def test_default_runner_builds_without_network() -> None:
    built = default_runner(Settings(gemini_api_key="g"), print, FakeStore())
    assert isinstance(built, ExtractionRunner)


def test_failover_needs_a_provider() -> None:
    with pytest.raises(ValueError):
        FailoverExtractor([])


# --- reading a run -----------------------------------------------------------------


def record(video_id: str, text: str | None, language: str = "en") -> dict[str, Any]:
    inner = None if text is None else {"text": text, "language": language, "caption_type": "auto"}
    return {
        "details": {"video_id": video_id, "title": f"title {video_id}"},
        "transcript": {"video_id": video_id, "status": "ok", "transcript": inner},
    }


def write_run(folder: Path, name: str, records: list[dict[str, Any]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(
        json.dumps({"summary": {"product": "Phone X"}, "videos": records}), encoding="utf-8"
    )
    return path


def test_load_run_videos_keeps_english_and_hindi_and_cleans(tmp_path: Path) -> None:
    path = write_run(
        tmp_path,
        "r.json",
        [
            record("a0000000001", "[Music] hello &amp; welcome"),
            record("a0000000002", None),
            record("a0000000003", "[संगीत]"),  # nothing left after cleaning
            record("a0000000004", "bonjour à tous", language="fr"),
            record("a0000000005", "नमस्ते दोस्तों", language="hi"),
        ],
    )
    run = load_run_videos(path)
    assert run.product == "Phone X"
    assert [v.video_id for v in run.videos] == ["a0000000001", "a0000000005"]
    assert run.videos[0].text == "hello & welcome"
    assert run.videos[0].title == "title a0000000001"
    assert (run.no_transcript, run.other_language) == (2, 1)


def test_load_run_videos_rejects_unreadable_files(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not a readable run file"):
        load_run_videos(bad)
    with pytest.raises(ValueError):
        load_run_videos(tmp_path / "missing.json")


def test_a_record_and_its_file_give_the_same_videos(tmp_path: Path) -> None:
    records = [record("a0000000001", "hello &amp; welcome"), record("a0000000002", None)]
    path = write_run(tmp_path, "r.json", records)
    from_record = run_videos_from_record(
        {"summary": {"product": "Phone X"}, "videos": records}, path
    )
    assert from_record == load_run_videos(path)
    assert from_record.run_path == path


@pytest.mark.parametrize("bad", [[], {}, {"summary": {"product": "Phone X"}}, {"videos": []}])
def test_a_malformed_record_is_a_value_error(tmp_path: Path, bad: Any) -> None:
    with pytest.raises(ValueError, match="not a readable run file"):
        run_videos_from_record(bad, Path("r.json"))
    path = tmp_path / "r.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="not a readable run file"):
        load_run_videos(path)


@pytest.mark.parametrize("started_at", [
    "2026-12-20T10:00:05+00:00", "2026-12-20T15:30:05.123456+05:30", "2026-12-20T10:00:05",
])
def test_run_file_path_is_the_name_the_collector_uses(tmp_path: Path, started_at: str) -> None:
    run = {"summary": {"product": "Phone X", "started_at": started_at}}
    assert run_file_path(run, tmp_path) == tmp_path / "phone-x" / "2026-12-20T10-00-05Z.json"


@pytest.mark.parametrize("bad", [
    {}, {"summary": {"product": "Phone X"}},
    {"summary": {"product": "Phone X", "started_at": "yesterday"}},
])
def test_run_file_path_needs_a_start_time(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="not a readable run"):
        run_file_path(bad)


# --- combining ---------------------------------------------------------------------


def test_overall_verdict_majority_then_latest_piece() -> None:
    assert overall_verdict([]) is None
    assert overall_verdict(["positive", "negative", "positive"]) == "positive"
    assert overall_verdict(["positive", "negative"]) == "negative"  # tie: the last piece
    assert overall_verdict(["neutral", "positive", "positive", "neutral"]) == "neutral"


def test_combine_removes_repeats_but_keeps_a_change_of_opinion() -> None:
    def aspect(name: str, sentiment: str) -> Aspect:
        return Aspect.model_validate(
            {"name": name, "sentiment": sentiment, "evidence": "some words here"}
        )

    claim = Claim(text="Battery lasts 2 days", evidence="it lasts two days")
    flag = RedFlag(type="safety", description="Phone overheats", evidence="it gets very hot")
    one = VideoExtraction(
        overall_sentiment="positive",
        aspects=[aspect("battery", "positive"), aspect("camera", "positive")],
        claims=[claim],
        red_flags=[flag],
    )
    two = VideoExtraction(
        overall_sentiment="negative",
        aspects=[aspect("Camera", "positive"), aspect("battery", "negative")],
        claims=[Claim(text="battery lasts 2 days!", evidence="it lasts two days")],
        red_flags=[RedFlag(type="safety", description="phone overheats.", evidence="it is so hot")],
    )
    view = combine([one, two])
    assert view.overall_sentiment == "negative"
    assert [(a.name, a.sentiment) for a in view.aspects] == [
        ("battery", "positive"), ("camera", "positive"), ("battery", "negative")
    ]
    assert view.claims == [claim]
    assert view.red_flags == [flag]


def test_video_status() -> None:
    ok, bad = PieceOutcome(1, "ok"), PieceOutcome(2, "failed")
    assert video_status([ok, ok]) == "ok"
    assert video_status([ok, bad]) == "partial"
    assert video_status([bad]) == "failed"
    assert video_status([]) == "failed"


# --- one run -----------------------------------------------------------------------


def test_extracts_every_piece_and_drops_fake_quotes(tmp_path: Path) -> None:
    store = FakeStore()
    assert PARTS == 3
    main = FakeLLM("gemini", default=answer(fake=True))
    lines: list[str] = []
    summary = runner(tmp_path, main, FakeLLM("groq"), lines=lines, store=store).run(
        videos(source()))

    data = saved(store)
    assert data["status"] == "ok"
    assert data["prompt_version"] == PROMPT_VERSION
    assert data["created_at"] == NOW.isoformat()
    assert (data["product"], data["language"]) == ("Phone X", "en")
    assert [p["part"] for p in data["pieces"]] == [1, 2, 3]
    assert all(p["model"] == "gemini:gemini-model" for p in data["pieces"])
    assert all((p["quotes_checked"], p["quotes_real"]) == (2, 1) for p in data["pieces"])
    assert all(len(p["result"]["aspects"]) == 1 for p in data["pieces"])  # fake one removed
    assert data["combined"]["overall_sentiment"] == "positive"
    assert [a["name"] for a in data["combined"]["aspects"]] == ["camera"]
    assert not (tmp_path / "ex").exists()  # no JSON copy

    c = summary.counts
    assert (c["videos_ok"], c["pieces_ok"], c["quotes_checked"], c["quotes_real"]) == (1, 3, 6, 3)
    assert (c["no_transcript"], c["other_language"]) == (2, 1)
    assert summary.pieces_by_model == {"gemini:gemini-model": 3}
    assert summary.stopped == "" and summary.failed == []
    assert lines == ["[1/1] en vid00000001: ok, 3/3 pieces, 3/6 quotes real (gemini:gemini-model)"]


def test_used_up_main_hands_the_rest_of_the_run_to_the_backup(tmp_path: Path) -> None:
    store = FakeStore()
    main = FakeLLM("gemini", GOOD, ProviderExhaustedError("gemini: daily free limit used up"))
    backup = FakeLLM("groq")
    summary = runner(tmp_path, main, backup, store=store).run(
        videos(source("vid00000001"), source("vid00000002"))
    )
    first = [p["model"] for p in saved(store, "vid00000001")["pieces"]]
    second = [p["model"] for p in saved(store, "vid00000002")["pieces"]]
    assert first == ["gemini:gemini-model", "groq:groq-model", "groq:groq-model"]
    assert second == ["groq:groq-model"] * 3
    assert main.calls == 2  # never asked again after it ran out
    assert summary.pieces_by_model == {"gemini:gemini-model": 1, "groq:groq-model": 5}
    assert summary.counts["videos_ok"] == 2


def test_rejected_key_switches_to_backup_at_once(tmp_path: Path) -> None:
    store = FakeStore()
    main = FakeLLM("gemini", ProviderAuthError("gemini: API key rejected (HTTP 400)"))
    backup = FakeLLM("groq")
    runner(tmp_path, main, backup, store=store).run(videos(source()))
    assert main.calls == 1
    assert {p["model"] for p in saved(store)["pieces"]} == {"groq:groq-model"}


def test_server_problem_moves_only_that_piece(tmp_path: Path) -> None:
    store = FakeStore()
    main = FakeLLM("gemini", GOOD, *unavailable())
    backup = FakeLLM("groq")
    runner(tmp_path, main, backup, store=store).run(videos(source()))
    models = [p["model"] for p in saved(store)["pieces"]]
    assert models == ["gemini:gemini-model", "groq:groq-model", "gemini:gemini-model"]
    assert backup.calls == 1


def test_server_problem_everywhere_fails_the_piece_only(tmp_path: Path) -> None:
    store = FakeStore()
    main = FakeLLM("gemini", *unavailable())
    backup = FakeLLM("groq", *[ProviderUnavailableError("groq: server problem")] * 4)
    summary = runner(tmp_path, main, backup, store=store).run(videos(source()))
    data = saved(store)
    assert data["status"] == "partial"
    assert [p["status"] for p in data["pieces"]] == ["failed", "ok", "ok"]
    assert "server problem" in data["pieces"][0]["error"]
    assert summary.stopped == ""
    assert summary.failed == ["vid00000001 part 1: groq: server problem"]


def test_wrong_form_fails_the_piece_without_failover(tmp_path: Path) -> None:
    store = FakeStore()
    main = FakeLLM("gemini", BAD, BAD, BAD, BAD)
    backup = FakeLLM("groq")
    summary = runner(tmp_path, main, backup, store=store).run(videos(source()))
    data = saved(store)
    assert data["status"] == "partial"
    assert data["pieces"][0]["status"] == "failed"
    assert data["pieces"][0]["attempts"] == 4
    assert backup.calls == 0
    assert summary.counts["videos_partial"] == 1
    assert summary.counts["pieces_failed"] == 1
    assert summary.failed[0].startswith("vid00000001 part 1: vid00000001: answer did not fit")


def test_everything_used_up_stops_and_saves_what_is_done(tmp_path: Path) -> None:
    out = ProviderExhaustedError("used up")
    main = FakeLLM("gemini", GOOD, out)
    backup = FakeLLM("groq", out)
    lines: list[str] = []
    store = FakeStore()
    summary = runner(tmp_path, main, backup, lines=lines, store=store).run(
        videos(source("vid00000001"), source("vid00000002"), source("vid00000003"))
    )
    data = saved(store, "vid00000001")
    assert data["status"] == "partial"
    assert [p["status"] for p in data["pieces"]] == ["ok", "failed", "failed"]
    assert data["pieces"][2]["error"].startswith("not done: ")
    assert store.records == {"vid00000001": data}
    assert summary.stopped == "used up; used up"
    assert summary.counts["videos_not_done"] == 2
    assert summary.failed == []  # "not done" is reported through `stopped`, not as failures
    assert (main.calls, backup.calls) == (2, 1)


def test_nothing_saved_when_the_first_piece_finds_everything_used_up(tmp_path: Path) -> None:
    main = FakeLLM("gemini", ProviderExhaustedError("used up"))
    lines: list[str] = []
    store = FakeStore()
    summary = runner(tmp_path, main, lines=lines, store=store).run(videos(source()))
    assert store.records == {}
    assert summary.counts["videos_not_done"] == 1
    assert lines == ["[1/1] en vid00000001: not done (used up)"]


def test_rerun_skips_finished_videos_and_retries_partial_ones(tmp_path: Path) -> None:
    short = transcript(200)
    store = FakeStore()
    first = FakeLLM("gemini", BAD, BAD, BAD, BAD)  # video 1 fails, video 2 is fine
    runner(tmp_path, first, store=store).run(
        videos(source("vid00000001", short), source("vid00000002", short))
    )
    assert saved(store, "vid00000001")["status"] == "failed"

    again = FakeLLM("gemini")
    lines: list[str] = []
    summary = runner(tmp_path, again, lines=lines, store=store).run(
        videos(source("vid00000001", short), source("vid00000002", short))
    )
    assert again.calls == 1  # only the failed video was asked again
    assert saved(store, "vid00000001")["status"] == "ok"
    assert summary.counts["videos_already_done"] == 1
    assert lines[1] == "[2/2] en vid00000002: already done"

    redo = FakeLLM("gemini")
    runner(tmp_path, redo, store=store).run(
        videos(source("vid00000001", short), source("vid00000002", short)), redo=True
    )
    assert redo.calls == 2


def test_finished_videos_need_ok_status_and_current_prompt() -> None:
    def row(video_id: str, status: str, version: str) -> dict[str, Any]:
        return {"source_type": "video", "video_id": video_id, "status": status,
                "prompt_version": version}

    assert finished_videos([]) == set()
    assert finished_videos([
        row("done", "ok", PROMPT_VERSION),
        row("old", "ok", "v1-old"),
        row("half", "partial", PROMPT_VERSION),
        row("bad", "failed", PROMPT_VERSION),
        {"source_type": "comments", "video_id": "talk", "comments": []},
    ]) == {"done"}


def test_done_videos_are_read_from_the_store_once(tmp_path: Path) -> None:
    run = videos(source("vid00000001"), source("vid00000002"))
    store = FakeStore()
    runner(tmp_path, FakeLLM("gemini"), store=store).run(run)
    again = FakeLLM("gemini")
    summary = runner(tmp_path, again, store=store).run(run)
    assert again.calls == 0
    assert summary.counts["videos_already_done"] == 2
    assert store.loads == 2  # once per run, not once per video


def test_an_old_prompt_version_is_done_again(tmp_path: Path) -> None:
    store = FakeStore()
    runner(tmp_path, FakeLLM("gemini"), store=store).run(videos(source()))
    store.records["vid00000001"]["prompt_version"] = "v1-old"
    again = FakeLLM("gemini")
    runner(tmp_path, again, store=store).run(videos(source()))
    assert again.calls == PARTS
    assert store.records["vid00000001"]["prompt_version"] == PROMPT_VERSION


def test_a_database_error_stops_the_run_and_keeps_earlier_videos(tmp_path: Path) -> None:
    short = transcript(200)
    run = videos(*(source(f"vid0000000{i}", short) for i in range(1, 4)))
    store = FakeStore(fail_on="vid00000002")
    main = FakeLLM("gemini")
    with pytest.raises(DatabaseError, match="cannot connect"):
        runner(tmp_path, main, store=store).run(run)
    assert main.calls == 2  # the third video was never sent
    assert list(store.records) == ["vid00000001"]

    store.fail_on = ""
    again = FakeLLM("gemini")
    runner(tmp_path, again, store=store).run(run)
    assert again.calls == 2  # continues where it stopped


def test_extract_with_the_real_database(tmp_path: Path, built_db: Engine) -> None:
    store = Store(built_db)
    video_id = "vid00000001"
    store.save_run({
        "summary": {"product": "Phone X", "keywords": [], "started_at": NOW.isoformat()},
        "videos": [{
            **record(video_id, LONG),
            "comments": {"video_id": video_id, "status": "ok", "comments": []},
        }],
    })
    loaded = store.load_run("Phone X")
    assert loaded is not None
    run = run_videos_from_record(loaded, run_file_path(loaded, tmp_path / "runs"))

    summary = runner(tmp_path, FakeLLM("gemini"), store=store).run(run)
    assert (summary.counts["videos_ok"], summary.counts["db_rows_purged"]) == (1, 0)
    (row,) = store.load_extractions("Phone X")
    assert (row["status"], row["sponsor_group"]) == ("ok", "organic")
    assert [a["name"] for a in row["combined"]["aspects"]] == ["camera"]
    assert [p["part"] for p in row["pieces"]] == [1, 2, 3]

    again = FakeLLM("gemini")
    summary = runner(tmp_path, again, store=store).run(run)
    assert again.calls == 0
    assert summary.counts["videos_already_done"] == 1


def test_limit_and_chosen_videos(tmp_path: Path) -> None:
    short = transcript(200)
    run = videos(*(source(f"vid0000000{i}", short) for i in range(1, 5)))

    store = FakeStore()
    summary = runner(tmp_path, FakeLLM("gemini"), store=store).run(run, limit=2)
    assert summary.counts["videos_ok"] == 2
    assert list(store.records) == ["vid00000001", "vid00000002"]

    summary = runner(tmp_path, FakeLLM("gemini"), store=store).run(
        run, video_ids=["vid00000004", "nope0000000", "vid00000004"]
    )
    assert summary.counts["videos_ok"] == 1
    assert summary.counts["not_in_run_file"] == 1
    assert list(store.records)[2:] == ["vid00000004"]


# --- several calls at the same time (NFR-01) -----------------------------------------


class ThreadLLM(FakeLLM):
    """Answers by what `handle` returns for the video (its title) and part it is asked about."""

    def __init__(self, name: str, handle: Callable[[str, int], str]) -> None:
        super().__init__(name)
        self.handle = handle
        self.asked: list[tuple[str, int]] = []

    def complete(self, system: str, turns: list[Turn], schema: dict[str, Any]) -> LLMReply:
        title = re.search(r"vid\d{8}", turns[0].text)
        part = re.search(r"part (\d+) of", turns[0].text)
        assert title is not None
        key = (title.group(), int(part.group(1)) if part else 1)
        self.asked.append(key)
        return LLMReply(self.handle(*key), self.name, self.model, 100, 20, 0.5)


def named(number: int, text: str) -> VideoSource:
    video_id = f"vid{number:08d}"
    return VideoSource(video_id, video_id, "en", "auto", text)


def test_results_are_in_run_order_however_the_calls_finish(tmp_path: Path) -> None:
    run = videos(named(1, LONG), named(2, transcript(200)), named(3, LONG), named(4, GOOD))
    order = [(1, 1), (1, 2), (1, 3), (2, 1), (3, 1), (3, 2), (3, 3), (4, 1)]
    finished = [threading.Event() for _ in order]

    def check(video_id: str, part: int) -> str:
        if (video_id, part) == ("vid00000003", 2):
            raise LLMRequestError("gemini: refused")
        return answer("negative" if part == 2 else "positive", fake=part == 3)

    def backwards(video_id: str, part: int) -> str:
        """Each group of 4 calls finishes last one first, which needs 4 at the same time."""
        n = order.index((int(video_id[3:]), part))
        if n % 4 != 3:
            assert finished[n + 1].wait(10)
        finished[n].set()
        return check(video_id, part)

    assert LLM_WORKERS == 4
    seen = []
    for workers, handle in ((1, check), (LLM_WORKERS, backwards)):
        lines: list[str] = []
        store = FakeStore()
        summary = runner(tmp_path, ThreadLLM("gemini", handle), lines=lines, store=store,
                         workers=workers).run(run)
        seen.append((summary, lines, list(store.records.items())))
    assert seen[0] == seen[1]
    assert [v for v, _ in seen[1][2]] == [v.video_id for v in run.videos]
    assert seen[1][0].failed == ["vid00000003 part 2: gemini: refused"]


def test_main_used_up_while_calls_are_in_flight(tmp_path: Path) -> None:
    together = threading.Barrier(LLM_WORKERS)

    def used_up(video_id: str, part: int) -> str:
        together.wait(10)
        raise ProviderExhaustedError("gemini: used up")

    main = ThreadLLM("gemini", used_up)
    backup = ThreadLLM("groq", lambda video_id, part: GOOD)
    store = FakeStore()
    summary = runner(tmp_path, main, backup, store=store, workers=LLM_WORKERS).run(
        videos(*(named(n, LONG) for n in range(1, 5))))
    assert len(main.asked) == LLM_WORKERS  # only the calls already sent
    assert sorted(backup.asked) == [(f"vid{n:08d}", p) for n in range(1, 5) for p in (1, 2, 3)]
    assert summary.pieces_by_model == {"groq:groq-model": 12}
    assert (summary.counts["videos_ok"], summary.stopped) == (4, "")


def test_answers_that_arrive_after_the_stop_are_saved(tmp_path: Path) -> None:
    third_done = threading.Event()

    def handle(video_id: str, part: int) -> str:
        if video_id == "vid00000003":
            third_done.set()
        elif video_id != "vid00000001":
            assert third_done.wait(10)
            raise ProviderExhaustedError("used up")
        return GOOD

    llm = ThreadLLM("gemini", handle)
    lines: list[str] = []
    store = FakeStore()
    summary = runner(tmp_path, llm, lines=lines, store=store, workers=LLM_WORKERS).run(
        videos(*(named(n, transcript(200)) for n in range(1, 21))))
    assert list(store.records) == ["vid00000001", "vid00000003"]
    assert summary.stopped == "used up"
    assert (summary.counts["videos_ok"], summary.counts["videos_not_done"]) == (2, 18)
    assert len(llm.asked) <= LLM_WORKERS + 2  # the rest was never sent
    assert [line.split(" (")[0] for line in lines] == [
        "[1/20] en vid00000001: ok, 1/1 pieces, 1/1 quotes real",
        "[2/20] en vid00000002: not done",
        "[3/20] en vid00000003: ok, 1/1 pieces, 1/1 quotes real"]


def test_a_database_error_wastes_few_calls(tmp_path: Path) -> None:
    store = FakeStore(fail_on="vid00000002")
    llm = ThreadLLM("gemini", lambda video_id, part: GOOD)
    with pytest.raises(DatabaseError):
        runner(tmp_path, llm, store=store, workers=LLM_WORKERS).run(
            videos(*(named(n, transcript(200)) for n in range(1, 51))))
    assert list(store.records) == ["vid00000001"]
    assert len(llm.asked) <= 2 + 2 * LLM_WORKERS


def test_ctrl_c_stops_at_once_and_sends_nothing_more(tmp_path: Path) -> None:
    release = threading.Event()

    def handle(video_id: str, part: int) -> str:
        if video_id == "vid00000001":
            return GOOD
        if video_id == "vid00000003":
            assert store.saved.wait(10)
            _thread.interrupt_main()
        release.wait(30)  # an answer that takes very long
        return BAD  # would be asked again

    llm = ThreadLLM("gemini", handle)
    store = FakeStore()
    started = runner(tmp_path, llm, store=store, workers=LLM_WORKERS)
    with pytest.raises(KeyboardInterrupt):
        started.run(videos(*(named(n, transcript(200)) for n in range(1, 11))))
    assert list(store.records) == ["vid00000001"]
    sent = len(llm.asked)
    assert sent <= 1 + LLM_WORKERS
    release.set()
    for thread in threading.enumerate():
        if thread.name == "llm-call":
            thread.join(10)
            assert not thread.is_alive()
    assert len(llm.asked) == sent  # the bad answers were not asked again


# --- cleaning up -------------------------------------------------------------------


def old_file(path: Path, days: int) -> None:
    """A JSON copy as written before M4."""
    path.parent.mkdir(parents=True, exist_ok=True)
    created = (NOW - timedelta(days=days)).isoformat()
    path.write_text(json.dumps({"created_at": created}), encoding="utf-8")


def test_purge_deletes_old_broken_and_leftover_files(tmp_path: Path) -> None:
    assert purge_old_extractions(tmp_path / "missing", NOW) == 0
    folder = tmp_path / "phone-x"
    old_file(folder / "old.json", days=31)
    old_file(folder / "new.json", days=2)
    (folder / "broken.json").write_text("{", encoding="utf-8")
    (folder / "half.json.tmp").write_text("{}", encoding="utf-8")
    assert purge_old_extractions(tmp_path, NOW) == 3
    assert [p.name for p in folder.iterdir()] == ["new.json"]


def test_run_purges_old_files_first(tmp_path: Path) -> None:
    old = tmp_path / "ex" / "phone-x" / "gone0000000.json"
    old_file(old, days=40)
    store = FakeStore(purged={"comments": 4, "extractions": 3})
    summary = runner(tmp_path, FakeLLM("gemini"), store=store).run(videos())
    assert summary.counts["files_purged"] == 1
    assert summary.counts["db_rows_purged"] == 7
    assert store.purged_at == [NOW]
    assert not old.exists()
