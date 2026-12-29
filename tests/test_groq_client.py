import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from launch_radar.config import Settings
from launch_radar.extraction import check_evidence
from launch_radar.groq_client import DEFAULT_MODEL, GROQ_URL, GroqClient, parse_retry_after
from launch_radar.llm import (
    Extractor,
    LLMRequestError,
    ProviderAuthError,
    ProviderUnavailableError,
    RateLimitedError,
    Turn,
)

KEY = "gsk_test_SECRET_key_123"
GOOD = json.dumps({"overall_sentiment": "neutral"})

Handler = Callable[[httpx.Request], httpx.Response]


def make_client(handler: Handler, **kwargs: Any) -> GroqClient:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return GroqClient(KEY, http=http, **kwargs)


def ok_body(content: str | None = GOOD) -> dict[str, Any]:
    return {
        "model": "openai/gpt-oss-120b",
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 1500, "completion_tokens": 300},
    }


def error_body(message: str, code: str = "some_code") -> dict[str, Any]:
    return {"error": {"message": message, "type": "invalid_request_error", "code": code}}


def send(client: GroqClient) -> Any:
    return client.complete("SYSTEM", [Turn("user", "hello"), Turn("assistant", "x")], {})


def test_sends_the_right_request() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=ok_body())

    send(make_client(handler))
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == GROQ_URL
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert KEY not in str(request.url)
    body = json.loads(request.content)
    assert body["model"] == DEFAULT_MODEL
    assert body["messages"] == [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "x"},
    ]
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0


def test_model_can_be_changed() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["model"])
        return httpx.Response(200, json=ok_body())

    client = make_client(handler, model="openai/gpt-oss-20b")
    send(client)
    assert seen == ["openai/gpt-oss-20b"]
    assert client.model == "openai/gpt-oss-20b"


def test_reads_the_reply_tokens_and_time() -> None:
    times = iter([10.0, 12.5])
    client = make_client(
        lambda request: httpx.Response(200, json=ok_body()), timer=lambda: next(times)
    )
    reply = send(client)
    assert reply.text == GOOD
    assert reply.provider == "groq"
    assert reply.model == "openai/gpt-oss-120b"
    assert reply.input_tokens == 1500
    assert reply.output_tokens == 300
    assert reply.seconds == 2.5


def test_empty_content_becomes_empty_text() -> None:
    reply = send(make_client(lambda request: httpx.Response(200, json=ok_body(None))))
    assert reply.text == ""


def test_unexpected_reply_shape_is_a_provider_problem() -> None:
    client = make_client(lambda request: httpx.Response(200, json={"nothing": True}))
    with pytest.raises(ProviderUnavailableError, match="unexpected response"):
        send(client)


def test_rate_limit_reads_retry_after() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "7"}, json=error_body("Rate limit"))

    with pytest.raises(RateLimitedError) as info:
        send(make_client(handler))
    assert info.value.wait_s == 7.0
    assert "HTTP 429" in str(info.value)


def test_rate_limit_without_retry_after() -> None:
    client = make_client(lambda request: httpx.Response(429, json=error_body("Rate limit")))
    with pytest.raises(RateLimitedError) as info:
        send(client)
    assert info.value.wait_s is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [("7", 7.0), ("0.5", 0.5), (None, None), ("Wed, 23 Dec 2026 10:00:00 GMT", None), ("-3", None)],
)
def test_parse_retry_after(value: str | None, expected: float | None) -> None:
    assert parse_retry_after(value) == expected


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_key_says_which_setting_to_check(status: int) -> None:
    client = make_client(lambda request: httpx.Response(status, json=error_body("Invalid API Key")))
    with pytest.raises(ProviderAuthError, match="GROQ_API_KEY"):
        send(client)


@pytest.mark.parametrize("status", [498, 500, 502, 503])
def test_server_problems_can_be_retried(status: int) -> None:
    client = make_client(lambda request: httpx.Response(status, text="oops"))
    with pytest.raises(ProviderUnavailableError, match=f"HTTP {status}"):
        send(client)


def test_too_large_request_is_refused_with_a_reason() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(413, json=error_body("Request too large for model"))

    with pytest.raises(LLMRequestError, match="HTTP 413.*Request too large"):
        send(make_client(handler))


def test_other_bad_request_is_refused() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json=error_body("model not found", "model_not_found"))

    with pytest.raises(LLMRequestError, match="model not found"):
        send(make_client(handler))


def test_invalid_json_from_the_model_comes_back_as_a_reply() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = error_body("Failed to generate JSON", "json_validate_failed")
        body["error"]["failed_generation"] = '{"overall_sentiment": "positive",'
        return httpx.Response(400, json=body)

    reply = send(make_client(handler))
    assert reply.text == '{"overall_sentiment": "positive",'
    assert reply.input_tokens is None


def test_timeout_and_network_errors_can_be_retried() -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no internet", request=request)

    with pytest.raises(ProviderUnavailableError, match="timed out"):
        send(make_client(timeout))
    with pytest.raises(ProviderUnavailableError, match="ConnectError"):
        send(make_client(offline))


@pytest.mark.parametrize("status", [400, 401, 403, 413, 429, 500])
def test_key_never_appears_in_errors(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=error_body(f"bad key {KEY} given"))

    with pytest.raises(Exception) as info:
        send(make_client(handler))
    assert KEY not in str(info.value)
    assert KEY not in repr(info.value)


def test_missing_key_is_rejected_early() -> None:
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqClient("")


def test_describes_itself() -> None:
    client = make_client(lambda request: httpx.Response(200, json=ok_body()))
    assert client.provider == "groq"
    assert client.model == DEFAULT_MODEL
    assert client.min_interval_s == 6.0


def test_extractor_retries_after_groq_rejects_the_json() -> None:
    answers = iter(
        [
            httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Failed to generate JSON",
                        "code": "json_validate_failed",
                        "failed_generation": "{broken",
                    }
                },
            ),
            httpx.Response(200, json=ok_body()),
        ]
    )
    client = make_client(lambda request: next(answers))
    extractor = Extractor(client, sleep=lambda seconds: None, jitter=lambda: 0.0)
    outcome = extractor.extract("abc123def45", "some transcript text")
    assert outcome.attempts == 2
    assert outcome.extraction.model == "groq:openai/gpt-oss-120b"


# --- real network check, run by hand with: pytest -m smoke ----------------------

SMOKE_TEXT = (
    "I have used this phone for two weeks. The camera is honestly fantastic in daylight, "
    "but the battery barely lasts one day with heavy use. It also gets quite warm while "
    "gaming. For the price, I would still recommend it to most people."
)


@pytest.mark.smoke
def test_smoke_real_groq_extraction() -> None:
    settings = Settings.from_env()
    if not settings.groq_api_key:
        pytest.skip("GROQ_API_KEY is not set")
    extractor = Extractor(GroqClient(settings.groq_api_key))
    outcome = extractor.extract("smoketest01", SMOKE_TEXT, product="Test Phone")
    report = check_evidence(outcome.extraction.result, SMOKE_TEXT)
    assert outcome.extraction.result.aspects
    assert report.verified >= 1


# --- thinking and cut-off answers (M3 step 5) ---------------------------------------


def test_reasoning_effort_is_sent_only_when_asked() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=ok_body())

    send(make_client(handler))
    low = make_client(handler, reasoning_effort="low")
    send(low)
    assert "reasoning_effort" not in bodies[0]
    assert bodies[1]["reasoning_effort"] == "low"
    assert low.reasoning_effort == "low"


def test_cut_off_answer_is_refused_with_the_token_counts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = ok_body('{"items": [{"n": 1')
        body["choices"][0]["finish_reason"] = "length"
        body["usage"]["completion_tokens"] = 3072
        body["usage"]["completion_tokens_details"] = {"reasoning_tokens": 2875}
        return httpx.Response(200, json=body)

    with pytest.raises(LLMRequestError, match=r"cut off .* 3072 tokens \(2875 spent thinking\)"):
        send(make_client(handler))


def test_cut_off_answer_is_not_asked_again() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        body = ok_body("{")
        body["choices"][0]["finish_reason"] = "length"
        return httpx.Response(200, json=body)

    extractor = Extractor(make_client(handler), sleep=lambda s: None, jitter=lambda: 0.0)
    with pytest.raises(LLMRequestError, match="cut off"):
        extractor.extract("v1", "some transcript text here", product="Phone")
    assert len(calls) == 1
