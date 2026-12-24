import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from launch_radar.config import Settings
from launch_radar.extract import (
    BACKUP,
    MAIN,
    ExtractionRunner,
    FailoverExtractor,
    PieceOutcome,
    RunVideos,
    VideoSource,
    already_done,
    available_providers,
    combine,
    default_runner,
    find_latest_run,
    load_run_videos,
    make_client,
    overall_verdict,
    purge_old_extractions,
    video_status,
    write_json,
)
from launch_radar.extraction import Aspect, Claim, RedFlag, VideoExtraction
from launch_radar.gemini_client import GeminiClient
from launch_radar.groq_client import GroqClient
from launch_radar.llm import (
    Extractor,
    LLMReply,
    ProviderAuthError,
    ProviderExhaustedError,
    ProviderUnavailableError,
    Turn,
)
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


def extractor(client: FakeLLM) -> tuple[str, Extractor]:
    quiet = Extractor(client, sleep=lambda s: None, jitter=lambda: 0.0, clock=lambda: NOW)
    return client.name, quiet


def source(video_id: str = "vid00000001", text: str = LONG) -> VideoSource:
    return VideoSource(video_id, "SOME TITLE", "en", "auto", text)


def videos(*sources: VideoSource) -> RunVideos:
    return RunVideos("Phone X", Path("data/runs/phone-x/run.json"), list(sources), 2, 1)


def runner(tmp_path: Path, *clients: FakeLLM, lines: list[str] | None = None) -> ExtractionRunner:
    log = lines if lines is not None else []
    return ExtractionRunner(
        [extractor(c) for c in clients],
        out_dir=tmp_path / "ex",
        clock=lambda: NOW,
        timer=lambda: 0.0,
        progress=log.append,
    )


def saved(tmp_path: Path, video_id: str = "vid00000001") -> dict[str, Any]:
    path = tmp_path / "ex" / "phone-x" / f"{video_id}.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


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
    assert isinstance(default_runner(Settings(gemini_api_key="g"), print), ExtractionRunner)


def test_failover_needs_a_provider() -> None:
    with pytest.raises(ValueError):
        FailoverExtractor([])


# --- run files ---------------------------------------------------------------------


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


def test_find_latest_run_picks_the_newest(tmp_path: Path) -> None:
    assert find_latest_run("Phone X", tmp_path) is None
    folder = tmp_path / "phone-x"
    write_run(folder, "2026-12-01T10-00-00Z.json", [])
    newest = write_run(folder, "2026-12-20T10-00-00Z.json", [])
    assert find_latest_run("Phone X", tmp_path) == newest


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
    assert PARTS == 3
    main = FakeLLM("gemini", default=answer(fake=True))
    lines: list[str] = []
    summary = runner(tmp_path, main, FakeLLM("groq"), lines=lines).run(videos(source()))

    data = saved(tmp_path)
    assert data["status"] == "ok"
    assert data["prompt_version"] == PROMPT_VERSION
    assert data["created_at"] == NOW.isoformat()
    assert (data["product"], data["language"], data["title"]) == ("Phone X", "en", "SOME TITLE")
    assert [p["part"] for p in data["pieces"]] == [1, 2, 3]
    assert all(p["model"] == "gemini:gemini-model" for p in data["pieces"])
    assert all((p["quotes_checked"], p["quotes_real"]) == (2, 1) for p in data["pieces"])
    assert all(len(p["result"]["aspects"]) == 1 for p in data["pieces"])  # fake one removed
    assert data["combined"]["overall_sentiment"] == "positive"
    assert [a["name"] for a in data["combined"]["aspects"]] == ["camera"]
    assert not (tmp_path / "ex" / "phone-x" / "vid00000001.json.tmp").exists()

    c = summary.counts
    assert (c["videos_ok"], c["pieces_ok"], c["quotes_checked"], c["quotes_real"]) == (1, 3, 6, 3)
    assert (c["no_transcript"], c["other_language"]) == (2, 1)
    assert summary.pieces_by_model == {"gemini:gemini-model": 3}
    assert summary.stopped == "" and summary.failed == []
    assert summary.out_dir == tmp_path / "ex" / "phone-x"
    assert lines == ["[1/1] en vid00000001: ok, 3/3 pieces, 3/6 quotes real (gemini:gemini-model)"]


def test_used_up_main_hands_the_rest_of_the_run_to_the_backup(tmp_path: Path) -> None:
    main = FakeLLM("gemini", GOOD, ProviderExhaustedError("gemini: daily free limit used up"))
    backup = FakeLLM("groq")
    summary = runner(tmp_path, main, backup).run(
        videos(source("vid00000001"), source("vid00000002"))
    )
    first = [p["model"] for p in saved(tmp_path, "vid00000001")["pieces"]]
    second = [p["model"] for p in saved(tmp_path, "vid00000002")["pieces"]]
    assert first == ["gemini:gemini-model", "groq:groq-model", "groq:groq-model"]
    assert second == ["groq:groq-model"] * 3
    assert main.calls == 2  # never asked again after it ran out
    assert summary.pieces_by_model == {"gemini:gemini-model": 1, "groq:groq-model": 5}
    assert summary.counts["videos_ok"] == 2


def test_rejected_key_switches_to_backup_at_once(tmp_path: Path) -> None:
    main = FakeLLM("gemini", ProviderAuthError("gemini: API key rejected (HTTP 400)"))
    backup = FakeLLM("groq")
    runner(tmp_path, main, backup).run(videos(source()))
    assert main.calls == 1
    assert {p["model"] for p in saved(tmp_path)["pieces"]} == {"groq:groq-model"}


def test_server_problem_moves_only_that_piece(tmp_path: Path) -> None:
    main = FakeLLM("gemini", GOOD, *unavailable())
    backup = FakeLLM("groq")
    runner(tmp_path, main, backup).run(videos(source()))
    models = [p["model"] for p in saved(tmp_path)["pieces"]]
    assert models == ["gemini:gemini-model", "groq:groq-model", "gemini:gemini-model"]
    assert backup.calls == 1


def test_server_problem_everywhere_fails_the_piece_only(tmp_path: Path) -> None:
    main = FakeLLM("gemini", *unavailable())
    backup = FakeLLM("groq", *[ProviderUnavailableError("groq: server problem")] * 4)
    summary = runner(tmp_path, main, backup).run(videos(source()))
    data = saved(tmp_path)
    assert data["status"] == "partial"
    assert [p["status"] for p in data["pieces"]] == ["failed", "ok", "ok"]
    assert "server problem" in data["pieces"][0]["error"]
    assert summary.stopped == ""
    assert summary.failed == ["vid00000001 part 1: groq: server problem"]


def test_wrong_form_fails_the_piece_without_failover(tmp_path: Path) -> None:
    main = FakeLLM("gemini", BAD, BAD, BAD, BAD)
    backup = FakeLLM("groq")
    summary = runner(tmp_path, main, backup).run(videos(source()))
    data = saved(tmp_path)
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
    summary = runner(tmp_path, main, backup, lines=lines).run(
        videos(source("vid00000001"), source("vid00000002"), source("vid00000003"))
    )
    data = saved(tmp_path, "vid00000001")
    assert data["status"] == "partial"
    assert [p["status"] for p in data["pieces"]] == ["ok", "failed", "failed"]
    assert data["pieces"][2]["error"].startswith("not done: ")
    assert not (tmp_path / "ex" / "phone-x" / "vid00000002.json").exists()
    assert summary.stopped == "used up; used up"
    assert summary.counts["videos_not_done"] == 2
    assert summary.failed == []  # "not done" is reported through `stopped`, not as failures
    assert (main.calls, backup.calls) == (2, 1)


def test_nothing_saved_when_the_first_piece_finds_everything_used_up(tmp_path: Path) -> None:
    main = FakeLLM("gemini", ProviderExhaustedError("used up"))
    lines: list[str] = []
    summary = runner(tmp_path, main, lines=lines).run(videos(source()))
    assert not (tmp_path / "ex" / "phone-x" / "vid00000001.json").exists()
    assert summary.counts["videos_not_done"] == 1
    assert lines == ["[1/1] en vid00000001: not done (used up)"]


def test_rerun_skips_finished_videos_and_retries_partial_ones(tmp_path: Path) -> None:
    short = transcript(200)
    first = FakeLLM("gemini", BAD, BAD, BAD, BAD)  # video 1 fails, video 2 is fine
    runner(tmp_path, first).run(videos(source("vid00000001", short), source("vid00000002", short)))
    assert saved(tmp_path, "vid00000001")["status"] == "failed"

    again = FakeLLM("gemini")
    lines: list[str] = []
    summary = runner(tmp_path, again, lines=lines).run(
        videos(source("vid00000001", short), source("vid00000002", short))
    )
    assert again.calls == 1  # only the failed video was asked again
    assert saved(tmp_path, "vid00000001")["status"] == "ok"
    assert summary.counts["videos_already_done"] == 1
    assert lines[1] == "[2/2] en vid00000002: already done"

    redo = FakeLLM("gemini")
    runner(tmp_path, redo).run(
        videos(source("vid00000001", short), source("vid00000002", short)), redo=True
    )
    assert redo.calls == 2


def test_already_done_needs_ok_status_and_current_prompt(tmp_path: Path) -> None:
    path = tmp_path / "v.json"
    assert not already_done(path)
    write_json(path, {"status": "ok", "prompt_version": PROMPT_VERSION})
    assert already_done(path)
    write_json(path, {"status": "ok", "prompt_version": "v1-old"})
    assert not already_done(path)
    write_json(path, {"status": "partial", "prompt_version": PROMPT_VERSION})
    assert not already_done(path)
    path.write_text("{broken", encoding="utf-8")
    assert not already_done(path)


def test_limit_and_chosen_videos(tmp_path: Path) -> None:
    short = transcript(200)
    run = videos(*(source(f"vid0000000{i}", short) for i in range(1, 5)))

    summary = runner(tmp_path, FakeLLM("gemini")).run(run, limit=2)
    assert summary.counts["videos_ok"] == 2
    assert (tmp_path / "ex" / "phone-x" / "vid00000002.json").exists()
    assert not (tmp_path / "ex" / "phone-x" / "vid00000003.json").exists()

    summary = runner(tmp_path, FakeLLM("gemini")).run(
        run, video_ids=["vid00000004", "nope0000000", "vid00000004"]
    )
    assert summary.counts["videos_ok"] == 1
    assert summary.counts["not_in_run_file"] == 1
    assert (tmp_path / "ex" / "phone-x" / "vid00000004.json").exists()


# --- cleaning up -------------------------------------------------------------------


def test_purge_deletes_old_broken_and_leftover_files(tmp_path: Path) -> None:
    assert purge_old_extractions(tmp_path / "missing", NOW) == 0
    folder = tmp_path / "phone-x"
    write_json(folder / "old.json", {"created_at": (NOW - timedelta(days=31)).isoformat()})
    write_json(folder / "new.json", {"created_at": (NOW - timedelta(days=2)).isoformat()})
    (folder / "broken.json").write_text("{", encoding="utf-8")
    (folder / "half.json.tmp").write_text("{}", encoding="utf-8")
    assert purge_old_extractions(tmp_path, NOW) == 3
    assert [p.name for p in folder.iterdir()] == ["new.json"]


def test_run_purges_old_files_first(tmp_path: Path) -> None:
    old = tmp_path / "ex" / "phone-x" / "gone0000000.json"
    write_json(old, {"created_at": (NOW - timedelta(days=40)).isoformat()})
    summary = runner(tmp_path, FakeLLM("gemini")).run(videos())
    assert summary.counts["files_purged"] == 1
    assert not old.exists()
