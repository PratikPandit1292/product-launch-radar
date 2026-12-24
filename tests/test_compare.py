import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from launch_radar.compare import (
    CANDIDATES,
    Candidate,
    CandidateRun,
    CountingClient,
    PieceResult,
    Sample,
    agreement,
    gate_failures,
    load_samples,
    main,
    make_client,
    purge_old_evals,
    render_side_by_side,
    render_summary,
    run_candidate,
    summarize,
    write_outputs,
)
from launch_radar.config import Settings
from launch_radar.extraction import VideoExtraction
from launch_radar.gemini_client import GeminiClient
from launch_radar.groq_client import GroqClient
from launch_radar.llm import (
    LLMClient,
    LLMReply,
    LLMRequestError,
    ProviderExhaustedError,
    ProviderUnavailableError,
    RateLimitedError,
    Turn,
)
from launch_radar.preprocess import chunk_text

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
CAND = Candidate("test-v2", "gemini", "fake-model", "v2")


def words(count: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(count))


def answer(
    overall: str = "positive",
    aspects: tuple[tuple[str, str, str], ...] = (("camera", "positive", "w1 w2 w3"),),
) -> str:
    return json.dumps(
        {
            "overall_sentiment": overall,
            "aspects": [{"name": n, "sentiment": s, "evidence": e} for n, s, e in aspects],
        }
    )


GOOD = answer()
BAD = json.dumps({"overall_sentiment": "great"})


class FakeClient:
    """Plays back scripted answers (a string is a reply, an exception is raised); when the
    script runs out it keeps answering `default`."""

    def __init__(self, *script: str | Exception, default: str = GOOD) -> None:
        self.script = list(script)
        self.default = default
        self.systems: list[str] = []

    @property
    def provider(self) -> str:
        return "fake"

    @property
    def model(self) -> str:
        return "fake-model"

    @property
    def min_interval_s(self) -> float:
        return 0.0

    def complete(self, system: str, turns: list[Turn], schema: dict[str, Any]) -> LLMReply:
        self.systems.append(system)
        item = self.script.pop(0) if self.script else self.default
        if isinstance(item, Exception):
            raise item
        return LLMReply(item, "fake", "fake-model", 1000, 200, 2.0)


def video(
    video_id: str,
    language: str | None,
    text: str = "",
    views: int = 100,
    title: str = "A title",
) -> dict[str, Any]:
    transcript = (
        None
        if language is None
        else {"video_id": video_id, "language": language, "caption_type": "auto", "text": text}
    )
    return {
        "details": {"video_id": video_id, "title": title, "views": views},
        "transcript": {"video_id": video_id, "status": "ok", "transcript": transcript},
    }


def write_run(
    runs_dir: Path, slug: str, name: str, product: str, videos: list[dict[str, Any]]
) -> None:
    folder = runs_dir / slug
    folder.mkdir(parents=True, exist_ok=True)
    data = {"schema": 1, "summary": {"product": product}, "videos": videos}
    (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def sample(video_id: str = "vid00000001", language: str = "en", text: str = "") -> Sample:
    return Sample(
        video_id=video_id,
        product="Phone",
        language=language,
        caption_type="auto",
        title="SECRET TITLE",
        views=10,
        words=400,
        parts=1,
        text=text or words(400),
    )


def no_sleep(seconds: float) -> None:
    pass


def run(client: LLMClient, samples: list[Sample], candidate: Candidate = CAND) -> CandidateRun:
    return run_candidate(candidate, client, samples, sleep=no_sleep, timer=lambda: 0.0)


# --- load_samples ------------------------------------------------------------------


def test_samples_take_turns_between_products_most_viewed_first(tmp_path: Path) -> None:
    text = words(400)
    write_run(
        tmp_path,
        "phone",
        "2026-12-14T10-00-00Z",
        "Phone",
        [video(f"p{v:010d}", "en", text, views=v) for v in (10, 50, 30, 20)],
    )
    write_run(
        tmp_path,
        "car",
        "2026-12-14T11-00-00Z",
        "Car",
        [video(f"c{v:010d}", "en", text, views=v) for v in (5, 7, 6)],
    )
    chosen = load_samples(tmp_path, per_language=5)
    # products in name order (Car, Phone), each most-viewed first, taking turns
    assert [s.video_id for s in chosen] == [
        "c0000000007",
        "p0000000050",
        "c0000000006",
        "p0000000030",
        "c0000000005",
    ]
    assert load_samples(tmp_path, per_language=5) == chosen  # same every time


def test_samples_put_english_first_then_hindi(tmp_path: Path) -> None:
    text = words(400)
    write_run(
        tmp_path,
        "phone",
        "2026-12-14T10-00-00Z",
        "Phone",
        [video("hi000000001", "hi", text), video("en000000001", "en", text)],
    )
    assert [s.language for s in load_samples(tmp_path)] == ["en", "hi"]


def test_samples_skip_short_missing_and_other_languages(tmp_path: Path) -> None:
    write_run(
        tmp_path,
        "phone",
        "2026-12-14T10-00-00Z",
        "Phone",
        [
            video("short000001", "en", words(300)),
            video("none0000001", None),
            video("tamil000001", "ta", words(400)),
            video("[Music]0001", "en", "[Music] " * 500),
            video("keep0000001", "en", words(301)),
        ],
    )
    assert [s.video_id for s in load_samples(tmp_path)] == ["keep0000001"]


def test_samples_use_the_newest_copy_of_a_video(tmp_path: Path) -> None:
    text = words(400)
    write_run(tmp_path, "phone", "2026-12-01T10-00-00Z", "Phone", [
        video("same0000001", "en", text, title="old title")
    ])
    write_run(tmp_path, "phone", "2026-12-14T10-00-00Z", "Phone", [
        video("same0000001", "en", text, title="new title")
    ])
    chosen = load_samples(tmp_path)
    assert len(chosen) == 1
    assert chosen[0].title == "new title"


def test_sample_holds_piece_one_of_the_cleaned_text(tmp_path: Path) -> None:
    text = "[संगीत] " + words(2500)
    write_run(
        tmp_path, "phone", "2026-12-14T10-00-00Z", "Phone", [video("long0000001", "hi", text)]
    )
    (only,) = load_samples(tmp_path)
    pieces = chunk_text(words(2500))
    assert only.text == pieces[0].text
    assert only.parts == len(pieces) == 2
    assert only.words == 2500
    assert only.product == "Phone"
    assert only.caption_type == "auto"


def test_product_falls_back_to_the_folder_name(tmp_path: Path) -> None:
    folder = tmp_path / "xuv-3xo"
    folder.mkdir()
    data = {"videos": [video("car00000001", "en", words(400))]}
    (folder / "2026-12-14T10-00-00Z.json").write_text(json.dumps(data), encoding="utf-8")
    assert load_samples(tmp_path)[0].product == "xuv-3xo"


def test_no_run_files_gives_no_samples(tmp_path: Path) -> None:
    assert load_samples(tmp_path) == []


# --- run_candidate -----------------------------------------------------------------


def test_good_answers_are_scored() -> None:
    fake_quote = answer(
        aspects=(("camera", "positive", "w1 w2 w3"), ("price", "negative", "x y z"))
    )
    result = run(FakeClient(GOOD, fake_quote), [sample("a0000000001"), sample("b0000000001")])
    first, second = result.pieces
    assert first.status == "ok"
    assert (first.checked, first.verified, first.attempts) == (1, 1, 1)
    assert (second.checked, second.verified) == (2, 1)
    assert second.dropped == ("x y z",)
    assert first.input_tokens == 1000
    assert first.result is not None


def test_candidate_prompt_version_is_used() -> None:
    client = FakeClient()
    run(client, [sample()], Candidate("old", "groq", "m", "v1"))
    assert "Never join separate sentences" not in client.systems[0]
    client = FakeClient()
    run(client, [sample()], Candidate("new", "groq", "m", "v2"))
    assert "Never join separate sentences" in client.systems[0]


def test_wrong_forms_fail_one_piece_only() -> None:
    client = FakeClient(BAD, BAD, BAD, BAD, GOOD)
    result = run(client, [sample("a0000000001"), sample("b0000000001")])
    assert [p.status for p in result.pieces] == ["failed", "ok"]
    assert result.pieces[0].attempts == 4


def test_refused_request_fails_one_piece_only() -> None:
    result = run(FakeClient(LLMRequestError("blocked"), GOOD), [sample("a0000000001"),
                                                                 sample("b0000000001")])
    assert [p.status for p in result.pieces] == ["failed", "ok"]
    assert result.pieces[0].error == "blocked"


def test_daily_limit_skips_the_remaining_pieces() -> None:
    client = FakeClient(GOOD, RateLimitedError("daily", wait_s=99999.0))
    samples = [sample(f"v{i:010d}") for i in range(4)]
    result = run(client, samples)
    assert [p.status for p in result.pieces] == ["ok", "skipped", "skipped", "skipped"]
    assert "free limit used up" in result.pieces[3].error


def test_exhausted_error_from_adapter_also_skips() -> None:
    result = run(FakeClient(ProviderExhaustedError("gemini: daily")), [sample(), sample("v2")])
    assert [p.status for p in result.pieces] == ["skipped", "skipped"]


def test_slow_downs_and_server_problems_are_counted() -> None:
    client = FakeClient(RateLimitedError("slow", wait_s=1.0), ProviderUnavailableError("down"))
    result = run(client, [sample()])
    assert result.pieces[0].status == "ok"
    assert result.rate_limited == 1
    assert result.server_errors == 1


def test_progress_is_reported_per_piece() -> None:
    lines: list[str] = []
    run_candidate(CAND, FakeClient(), [sample()], sleep=no_sleep, timer=lambda: 0.0,
                  progress=lines.append)
    assert lines == ["test-v2 [1/1] en vid00000001: ok in 1 try, 1/1 quotes real"]


def test_counting_client_changes_nothing_else() -> None:
    inner = FakeClient()
    counting = CountingClient(inner)
    assert (counting.provider, counting.model, counting.min_interval_s) == (
        "fake",
        "fake-model",
        0.0,
    )
    assert counting.complete("s", [], {}).text == GOOD
    assert (counting.rate_limited, counting.server_errors) == (0, 0)


def test_wall_time_is_measured() -> None:
    times = iter([100.0, 103.5])
    result = run_candidate(CAND, FakeClient(), [], sleep=no_sleep, timer=lambda: next(times))
    assert result.wall_seconds == 3.5


# --- numbers -----------------------------------------------------------------------


def piece(
    status: str = "ok",
    language: str = "en",
    attempts: int = 1,
    checked: int = 4,
    verified: int = 4,
    overall: str = "positive",
    aspects: tuple[str, ...] = ("camera", "battery"),
    video_id: str = "v1",
) -> PieceResult:
    result = None
    if status == "ok":
        result = VideoExtraction.model_validate(
            {
                "overall_sentiment": overall,
                "aspects": [
                    {"name": n, "sentiment": "positive", "evidence": "one two three"}
                    for n in aspects
                ],
            }
        )
    return PieceResult(
        video_id=video_id,
        language=language,
        status=status,  # type: ignore[arg-type]
        attempts=attempts,
        input_tokens=1000 if status == "ok" else 0,
        output_tokens=300 if status == "ok" else 0,
        seconds=2.0 if status == "ok" else 0.0,
        result=result,
        checked=checked if status == "ok" else 0,
        verified=verified if status == "ok" else 0,
    )


def test_summary_numbers() -> None:
    s = summarize(
        [
            piece(attempts=1, checked=4, verified=4),
            piece(attempts=3, checked=6, verified=4, aspects=("camera",)),
            piece(status="failed", attempts=4),
            piece(status="skipped"),
        ]
    )
    assert (s.pieces, s.ok, s.failed, s.skipped) == (4, 2, 1, 1)
    assert s.first_try == 1
    assert s.avg_attempts == 2.0
    assert s.fake_ratio == 0.2  # 2 of 10 quotes not found
    assert s.avg_aspects == 1.5
    assert s.avg_input_tokens == 1000
    assert s.avg_seconds == 2.0


def test_summary_of_nothing_is_zero() -> None:
    s = summarize([])
    assert (s.pieces, s.ok, s.fake_ratio, s.avg_attempts) == (0, 0, 0.0, 0.0)


def make_run(*pieces: PieceResult, name: str = "c") -> CandidateRun:
    return CandidateRun(Candidate(name, "groq", "m", "v2"), tuple(pieces), 10.0, 2, 1)


def test_gates_pass_for_a_good_candidate() -> None:
    assert gate_failures(make_run(*[piece() for _ in range(10)])) == []


def test_gates_catch_each_problem() -> None:
    few_ok = make_run(*[piece() for _ in range(8)], piece(status="failed"), piece("failed"))
    assert gate_failures(few_ok) == ["valid form on only 8 of 10 pieces"]
    fakes = make_run(piece(checked=10, verified=8))
    assert gate_failures(fakes) == ["fake-quote ratio 20% is over 15%"]
    skipped = make_run(*[piece() for _ in range(9)], piece(status="skipped"))
    assert gate_failures(skipped) == ["daily limit ran out (1 pieces skipped)"]


def test_agreement_between_two_candidates() -> None:
    a = make_run(
        piece(video_id="v1", overall="positive", aspects=("camera", "battery")),
        piece(video_id="v2", overall="negative", aspects=("price",)),
        piece(video_id="v3", status="failed"),
    )
    b = make_run(
        piece(video_id="v1", overall="positive", aspects=("camera", "heat")),
        piece(video_id="v2", overall="positive", aspects=("price",)),
        piece(video_id="v3"),
    )
    g = agreement(a, b)
    assert g.shared == 2
    assert g.same_overall == 0.5
    assert g.topic_overlap == round((1 / 3 + 1) / 2, 2)


def test_agreement_with_no_aspects_counts_as_full_overlap() -> None:
    a = make_run(piece(aspects=()))
    assert agreement(a, a).topic_overlap == 1.0


# --- reports -----------------------------------------------------------------------


def two_runs() -> tuple[list[Sample], list[CandidateRun]]:
    samples = [sample("a0000000001", "en"), sample("b0000000001", "hi")]
    secret = answer(aspects=(("camera", "positive", "w1 w2 w3"), ("price", "negative",
                                                                   "zebra quote words")))
    first = run_candidate(Candidate("alpha", "groq", "m1", "v1"), FakeClient(secret, GOOD),
                          samples, sleep=no_sleep, timer=lambda: 0.0)
    second = run_candidate(Candidate("beta", "gemini", "m2", "v2", "low"),
                           FakeClient(GOOD, LLMRequestError("blocked by filter")),
                           samples, sleep=no_sleep, timer=lambda: 0.0)
    return samples, [first, second]


def test_summary_has_numbers_but_no_youtube_text() -> None:
    samples, runs = two_runs()
    text = render_summary(samples, runs, NOW)
    assert "alpha" in text and "beta" in text
    assert "| a0000000001 | Phone | en | auto | 400 | 1 |" in text
    assert "## Scores: Hindi" in text
    assert "| beta | gemini | m2 | v2 | low |" in text
    assert "Same verdict" in text
    # no quotes, no titles, no transcript words
    for forbidden in ("zebra quote words", "w1 w2 w3", "SECRET TITLE", "blocked by filter"):
        assert forbidden not in text


def test_summary_shows_gate_failures() -> None:
    samples, runs = two_runs()
    text = render_summary(samples, runs, NOW)
    assert "| alpha | groq | m1 | v1 | default | FAIL: fake-quote ratio 33% is over 15% |" in text
    assert "FAIL: valid form on only 1 of 2 pieces" in text


def test_side_by_side_shows_answers_marks_and_verdict_lines() -> None:
    samples, runs = two_runs()
    text = render_side_by_side(samples, runs)
    assert "SECRET TITLE" in text
    assert text.count("**Your verdict:**") == 2
    assert '- camera (positive): "w1 w2 w3" ✅' in text
    assert '- price (negative): "zebra quote words" ❌ not found' in text
    assert "_failed: blocked by filter_" in text


def test_side_by_side_shows_claims_and_red_flags() -> None:
    result = VideoExtraction.model_validate(
        {
            "overall_sentiment": "negative",
            "claims": [{"text": "battery lasts a day", "evidence": "w1 w2 w3"}],
            "red_flags": [{"type": "safety", "description": "gets hot", "evidence": "w5 w6 w7"}],
        }
    )
    pr = PieceResult("vid00000001", "en", "ok", attempts=1, result=result, checked=2, verified=2)
    text = render_side_by_side([sample()], [make_run(pr, name="x")])
    assert '- claim: battery lasts a day | "w1 w2 w3" ✅' in text
    assert '- RED FLAG safety: gets hot | "w5 w6 w7" ✅' in text


def test_side_by_side_marks_pieces_a_candidate_never_ran() -> None:
    text = render_side_by_side([sample("zzz00000001")], [make_run(piece(video_id="other"))])
    assert "_not run_" in text


def test_write_outputs_creates_three_files(tmp_path: Path) -> None:
    samples, runs = two_runs()
    paths = write_outputs(tmp_path, samples, runs, NOW)
    assert paths.folder == tmp_path / "compare-20261224T120000Z"
    assert paths.summary.read_text(encoding="utf-8").startswith("# LLM comparison")
    assert "Side by side" in paths.side_by_side.read_text(encoding="utf-8")
    data = json.loads(paths.results.read_text(encoding="utf-8"))
    assert data["created_at"] == NOW.isoformat()
    assert "text" not in data["samples"][0]
    assert data["runs"][0]["candidate"]["name"] == "alpha"
    assert data["runs"][0]["pieces"][0]["result"]["overall_sentiment"] == "positive"
    assert data["runs"][1]["pieces"][1]["result"] is None
    assert data["runs"][1]["gate_failures"]


# --- purge -------------------------------------------------------------------------


def test_purge_deletes_only_old_comparison_folders(tmp_path: Path) -> None:
    for name in (
        "compare-20261101T000000Z",  # 53 days old: deleted
        "compare-20261210T000000Z",  # 14 days old: kept
        "compare-notatime",  # odd name: kept
        "my-notes",  # not ours: kept
    ):
        (tmp_path / name).mkdir()
        (tmp_path / name / "file.txt").write_text("x", encoding="utf-8")
    (tmp_path / "compare-20260101T000000Z").write_text("a file, not a folder", encoding="utf-8")
    removed = purge_old_evals(tmp_path, NOW)
    assert removed == [tmp_path / "compare-20261101T000000Z"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "compare-20260101T000000Z",
        "compare-20261210T000000Z",
        "compare-notatime",
        "my-notes",
    ]


def test_purge_of_a_missing_folder_does_nothing(tmp_path: Path) -> None:
    assert purge_old_evals(tmp_path / "nope", NOW) == []


# --- candidates and main -----------------------------------------------------------


def test_candidates_match_the_plan() -> None:
    names = [c.name for c in CANDIDATES]
    assert len(names) == len(set(names)) == 6
    assert {c.prompt_version for c in CANDIDATES} == {"v1", "v2"}
    low = next(c for c in CANDIDATES if c.name == "gemini-lite-v2-low")
    assert low.thinking_level == "low"


def test_make_client_builds_the_right_adapter() -> None:
    settings = Settings(groq_api_key="g-key", gemini_api_key="m-key")
    groq = make_client(Candidate("a", "groq", "openai/gpt-oss-20b", "v2"), settings)
    gemini = make_client(Candidate("b", "gemini", "gemini-3.5-flash-lite", "v2"), settings)
    assert isinstance(groq, GroqClient) and groq.model == "openai/gpt-oss-20b"
    assert isinstance(gemini, GeminiClient) and gemini.model == "gemini-3.5-flash-lite"


KEYS = Settings(groq_api_key="g-key", gemini_api_key="m-key")


def run_main(tmp_path: Path, *args: str, settings: Settings = KEYS) -> tuple[int, list[str]]:
    lines: list[str] = []
    code = main(
        ["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "eval"), *args],
        settings=settings,
        client_factory=lambda candidate, s: FakeClient(),
        sleep=no_sleep,
        timer=lambda: 0.0,
        clock=lambda: NOW,
        out=lines.append,
    )
    return code, lines


def add_runs(tmp_path: Path) -> None:
    write_run(
        tmp_path / "runs",
        "phone",
        "2026-12-14T10-00-00Z",
        "Phone",
        [video("en000000001", "en", words(400)), video("hi000000001", "hi", words(400))],
    )


def test_main_runs_the_chosen_candidates_and_writes_files(tmp_path: Path) -> None:
    add_runs(tmp_path)
    (tmp_path / "eval" / "compare-20261001T000000Z").mkdir(parents=True)
    code, lines = run_main(tmp_path, "--candidates", "gemini-lite-v2,groq-120b-v2")
    assert code == 0
    assert any(line.startswith("Deleted old comparison folder") for line in lines)
    assert "Sample: 1 English + 1 Hindi pieces" in lines
    assert "Note: fewer usable transcripts than asked for in one language" in lines
    assert "--- gemini-lite-v2 ---" in lines and "--- groq-120b-v2 ---" in lines
    folder = tmp_path / "eval" / "compare-20261224T120000Z"
    assert (folder / "summary.md").is_file()
    assert (folder / "side_by_side.md").is_file()
    assert (folder / "results.json").is_file()


def test_main_uses_all_candidates_by_default(tmp_path: Path) -> None:
    add_runs(tmp_path)
    code, lines = run_main(tmp_path, "--per-language", "1")
    assert code == 0
    assert sum(line.startswith("--- ") for line in lines) == 6


@pytest.mark.parametrize("names", ["nope", "gemini-lite-v2,nope", " , "])
def test_main_rejects_unknown_candidates(tmp_path: Path, names: str) -> None:
    code, lines = run_main(tmp_path, "--candidates", names)
    assert code == 2
    assert lines[0].startswith("Unknown candidate(s)")


def test_main_rejects_bad_per_language(tmp_path: Path) -> None:
    code, lines = run_main(tmp_path, "--per-language", "0")
    assert code == 2


def test_main_names_the_missing_keys(tmp_path: Path) -> None:
    code, lines = run_main(tmp_path, settings=Settings())
    assert code == 2
    assert lines == ["Missing in .env: GEMINI_API_KEY, GROQ_API_KEY"]
    code, lines = run_main(
        tmp_path, "--candidates", "gemini-lite-v2", settings=Settings(groq_api_key="g")
    )
    assert lines == ["Missing in .env: GEMINI_API_KEY"]


def test_main_needs_usable_transcripts(tmp_path: Path) -> None:
    code, lines = run_main(tmp_path, "--candidates", "gemini-lite-v2")
    assert code == 2
    assert lines[-1].startswith("No usable English or Hindi transcripts")
