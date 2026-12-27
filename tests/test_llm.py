import json
from datetime import UTC, datetime
from typing import Any

import pytest

from launch_radar.extraction import ExtractionFormatError, VideoExtraction
from launch_radar.llm import (
    AllProvidersDownError,
    ExtractionFailedError,
    Extractor,
    Failover,
    LLMReply,
    LLMRequestError,
    Pacer,
    ProviderAuthError,
    ProviderExhaustedError,
    ProviderUnavailableError,
    RateLimitedError,
    Turn,
    ask_until_valid,
    call_with_backoff,
)
from launch_radar.prompts import PROMPT_VERSION

NOW = datetime(2026, 12, 23, 10, 0, tzinfo=UTC)
GOOD = json.dumps(
    {
        "overall_sentiment": "positive",
        "aspects": [
            {
                "name": "camera",
                "sentiment": "positive",
                "evidence": "the low-light photos are stunning",
            }
        ],
    }
)
BAD = json.dumps({"overall_sentiment": "great"})  # not one of the three labels


class FakeClient:
    """Plays back scripted answers: a string is a reply, an exception is raised."""

    def __init__(self, *script: str | Exception, min_interval_s: float = 0.0) -> None:
        self.script = list(script)
        self.calls: list[tuple[str, list[Turn]]] = []
        self._min_interval_s = min_interval_s

    @property
    def provider(self) -> str:
        return "fake"

    @property
    def model(self) -> str:
        return "fake-model"

    @property
    def min_interval_s(self) -> float:
        return self._min_interval_s

    def complete(self, system: str, turns: list[Turn], schema: dict[str, Any]) -> LLMReply:
        self.calls.append((system, list(turns)))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMReply(item, "fake", "fake-model", 100, 20, 0.5)


class Sleeps:
    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def no_jitter() -> float:
    return 0.0


def call(client: FakeClient, sleep: Sleeps, **kwargs: Any) -> LLMReply:
    return call_with_backoff(client, "system", [], {}, sleep=sleep, jitter=no_jitter, **kwargs)


# --- Pacer -------------------------------------------------------------------------


def test_pacer_waits_only_when_calls_are_too_close() -> None:
    # Timer readings: first call; second call's check, then its start after waiting;
    # third call's check, then its start.
    times = iter([0.0, 2.0, 6.0, 20.0, 20.0])
    sleep = Sleeps()
    pacer = Pacer(6.0, timer=lambda: next(times), sleep=sleep)
    pacer.wait()  # first call: never waits
    pacer.wait()  # 2 s later: waits the missing 4 s
    pacer.wait()  # 14 s later: no wait
    assert sleep.waits == [4.0]


def test_pacer_rejects_negative_interval() -> None:
    with pytest.raises(ValueError):
        Pacer(-1.0)


# --- call_with_backoff -------------------------------------------------------------


def test_success_needs_no_waiting() -> None:
    sleep = Sleeps()
    assert call(FakeClient("ok"), sleep).text == "ok"
    assert sleep.waits == []


def test_short_rate_limit_is_waited_out() -> None:
    sleep = Sleeps()
    client = FakeClient(RateLimitedError("slow down", wait_s=5.0), "ok")
    assert call(client, sleep).text == "ok"
    assert sleep.waits == [5.0]
    assert len(client.calls) == 2


def test_rate_limit_without_a_wait_uses_backoff() -> None:
    sleep = Sleeps()
    client = FakeClient(RateLimitedError("slow down"), RateLimitedError("slow down"), "ok")
    call(client, sleep)
    assert sleep.waits == [2.0, 4.0]


def test_long_rate_limit_stops_the_provider_without_waiting() -> None:
    sleep = Sleeps()
    client = FakeClient(RateLimitedError("daily limit", wait_s=7200.0), "never used")
    with pytest.raises(ProviderExhaustedError, match="free limit used up"):
        call(client, sleep)
    assert sleep.waits == []
    assert len(client.calls) == 1


def test_endless_rate_limits_stop_after_four_tries() -> None:
    sleep = Sleeps()
    client = FakeClient(*[RateLimitedError("slow down", wait_s=1.0) for _ in range(4)])
    with pytest.raises(ProviderExhaustedError, match="after 4 tries"):
        call(client, sleep)
    assert len(client.calls) == 4
    assert sleep.waits == [1.0, 1.0, 1.0]


def test_server_errors_wait_2_4_8_seconds_then_succeed() -> None:
    sleep = Sleeps()
    client = FakeClient(*[ProviderUnavailableError("down") for _ in range(3)], "ok")
    assert call(client, sleep).text == "ok"
    assert sleep.waits == [2.0, 4.0, 8.0]


def test_server_errors_give_up_after_four_tries() -> None:
    sleep = Sleeps()
    client = FakeClient(*[ProviderUnavailableError("down") for _ in range(4)])
    with pytest.raises(ProviderUnavailableError):
        call(client, sleep)
    assert len(client.calls) == 4
    assert sleep.waits == [2.0, 4.0, 8.0]


def test_backoff_adds_jitter() -> None:
    sleep = Sleeps()
    client = FakeClient(ProviderUnavailableError("down"), "ok")
    call_with_backoff(client, "s", [], {}, sleep=sleep, jitter=lambda: 0.5)
    assert sleep.waits == [2.5]


def test_refused_request_is_not_retried() -> None:
    sleep = Sleeps()
    client = FakeClient(LLMRequestError("bad key"), "never used")
    with pytest.raises(LLMRequestError):
        call(client, sleep)
    assert len(client.calls) == 1
    assert sleep.waits == []


def test_pacer_runs_before_every_try() -> None:
    sleep = Sleeps()
    pacer = Pacer(6.0, timer=lambda: 0.0, sleep=sleep)
    client = FakeClient(ProviderUnavailableError("down"), "ok")
    call(client, sleep, pacer=pacer)
    assert sleep.waits == [2.0, 6.0]  # backoff, then the pacer before the second try


def test_max_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError):
        call(FakeClient("ok"), Sleeps(), max_attempts=0)


# --- Extractor ---------------------------------------------------------------------


def extractor(client: FakeClient, sleep: Sleeps | None = None, **kwargs: Any) -> Extractor:
    return Extractor(
        client,
        clock=lambda: NOW,
        timer=lambda: 0.0,
        sleep=sleep or Sleeps(),
        jitter=no_jitter,
        **kwargs,
    )


def test_good_answer_becomes_a_checked_extraction() -> None:
    outcome = extractor(FakeClient(GOOD)).extract("abc123def45", "the low-light photos ...")
    extraction = outcome.extraction
    assert extraction.source_type == "video"
    assert extraction.source_id == "abc123def45"
    assert extraction.model == "fake:fake-model"
    assert extraction.prompt_version == PROMPT_VERSION
    assert extraction.created_at == NOW
    assert isinstance(extraction.result, VideoExtraction)
    assert extraction.result.aspects[0].name == "camera"
    assert outcome.attempts == 1


def test_prompts_carry_the_schema_and_the_text() -> None:
    client = FakeClient(GOOD)
    extractor(client).extract(
        "abc123def45", "THE TRANSCRIPT", product="iPhone 17", title="My review", part=2, parts=3
    )
    system, turns = client.calls[0]
    assert '"overall_sentiment"' in system
    assert [t.role for t in turns] == ["user"]
    assert "THE TRANSCRIPT" in turns[0].text
    assert "Product: iPhone 17" in turns[0].text
    assert "part 2 of 3" in turns[0].text


def test_wrong_form_is_sent_back_with_the_problems() -> None:
    client = FakeClient(BAD, GOOD)
    outcome = extractor(client).extract("abc123def45", "text")
    assert outcome.attempts == 2
    _, turns = client.calls[1]
    assert [t.role for t in turns] == ["user", "assistant", "user"]
    assert turns[1].text == BAD
    assert "overall_sentiment" in turns[2].text
    assert "'great'" in turns[2].text


def test_fenced_answer_is_accepted() -> None:
    outcome = extractor(FakeClient(f"```json\n{GOOD}\n```")).extract("abc123def45", "text")
    assert outcome.attempts == 1


def test_gives_up_after_three_retries() -> None:
    client = FakeClient(BAD, "not json", BAD, BAD, GOOD)
    with pytest.raises(ExtractionFailedError) as info:
        extractor(client).extract("abc123def45", "text")
    assert len(client.calls) == 4  # 1 try + 3 retries (FR-13)
    assert info.value.attempts == 4
    assert info.value.source_id == "abc123def45"
    assert info.value.problems
    assert "abc123def45" in str(info.value)


def test_retry_count_can_be_lowered() -> None:
    client = FakeClient(BAD, GOOD)
    with pytest.raises(ExtractionFailedError):
        extractor(client, max_format_retries=0).extract("abc123def45", "text")
    assert len(client.calls) == 1


def test_negative_retry_count_is_rejected() -> None:
    with pytest.raises(ValueError):
        extractor(FakeClient(), max_format_retries=-1)


def test_outcome_adds_up_tokens_and_time() -> None:
    outcome = extractor(FakeClient(BAD, GOOD)).extract("abc123def45", "text")
    assert outcome.input_tokens == 200
    assert outcome.output_tokens == 40
    assert outcome.seconds == 1.0


def test_calls_are_paced_with_the_providers_interval() -> None:
    sleep = Sleeps()
    client = FakeClient(BAD, GOOD, min_interval_s=6.0)
    extractor(client, sleep).extract("abc123def45", "text")
    assert sleep.waits == [6.0]


def test_provider_errors_pass_through() -> None:
    client = FakeClient(RateLimitedError("daily", wait_s=9999.0))
    with pytest.raises(ProviderExhaustedError):
        extractor(client).extract("abc123def45", "text")


def test_prompt_version_can_be_chosen() -> None:
    client = FakeClient(GOOD)
    outcome = extractor(client, prompt_version="v1").extract("abc123def45", "text")
    assert outcome.extraction.prompt_version == "v1"
    system, _ = client.calls[0]
    assert "Never join separate sentences" not in system


def test_newest_prompt_is_the_default() -> None:
    client = FakeClient(GOOD)
    extractor(client).extract("abc123def45", "text")
    system, _ = client.calls[0]
    assert "Never join separate sentences" in system


def test_unknown_prompt_version_is_rejected() -> None:
    with pytest.raises(ValueError):
        extractor(FakeClient(), prompt_version="v9")


# --- shared pieces: ask_until_valid and Failover ------------------------------------


def test_ask_until_valid_uses_any_parser() -> None:
    def parse(text: str) -> int:
        if not text.isdigit():
            raise ExtractionFormatError([f"'{text}' is not a number"])
        return int(text)

    client = FakeClient("abc", "42")
    value, replies = ask_until_valid(
        client, "system", {}, "question", parse, source_id="s1", sleep=Sleeps()
    )
    assert value == 42
    assert len(replies) == 2
    assert "'abc' is not a number" in client.calls[1][1][-1].text  # the problem went back

    with pytest.raises(ExtractionFailedError, match="after 2 tries"):
        ask_until_valid(
            FakeClient("a", "b"), "s", {}, "q", parse, source_id="s2", max_format_retries=1,
            sleep=Sleeps(),
        )


def test_failover_rules() -> None:
    calls: list[str] = []

    def task(name: str) -> str:
        calls.append(name)
        if name == "main":
            raise ProviderExhaustedError("main used up")
        return f"done by {name}"

    failover = Failover([("main", "main"), ("backup", "backup")])
    assert failover.call("x", task) == "done by backup"
    assert failover.call("y", task) == "done by backup"
    assert calls == ["main", "backup", "backup"]  # main never asked again

    down = Failover([("a", "a")])
    with pytest.raises(AllProvidersDownError, match="used up"):
        down.call("z", lambda w: (_ for _ in ()).throw(ProviderAuthError("key used up")))

    busy = Failover([("a", "a"), ("b", "b")])
    with pytest.raises(ProviderUnavailableError):
        busy.call("z", lambda w: (_ for _ in ()).throw(ProviderUnavailableError("busy")))

    with pytest.raises(ValueError):
        Failover([])
