import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from launch_radar.config import Settings
from launch_radar.extraction import check_evidence
from launch_radar.gemini_client import (
    API_REVISION,
    DEFAULT_MODEL,
    INTERACTIONS_URL,
    GeminiClient,
    GoogleError,
)
from launch_radar.llm import (
    Extractor,
    LLMRequestError,
    ProviderAuthError,
    ProviderExhaustedError,
    ProviderUnavailableError,
    RateLimitedError,
    Turn,
)

KEY = "AIza_test_SECRET_key_123"
GOOD = json.dumps({"overall_sentiment": "neutral"})

Handler = Callable[[httpx.Request], httpx.Response]


def make_client(handler: Handler, **kwargs: Any) -> GeminiClient:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return GeminiClient(KEY, http=http, **kwargs)


def ok_body(text: str = GOOD, status: str = "completed", thoughts: int = 40) -> dict[str, Any]:
    """Shaped like a real reply captured on 2026-12-24."""
    return {
        "status": status,
        "usage": {
            "total_tokens": 1540 + thoughts,
            "total_input_tokens": 1500,
            "total_output_tokens": 40,
            "total_thought_tokens": thoughts,
        },
        "steps": [
            {"signature": "EqQB...", "type": "thought"},
            {"content": [{"text": text, "type": "text"}], "type": "model_output"},
        ],
        "object": "interaction",
        "model": "gemini-3.5-flash-lite",
    }


def interactions_error(code: str, message: str = "something went wrong") -> dict[str, Any]:
    return {"error": {"message": message, "code": code}}


def legacy_error(
    code: int, status: str, message: str, details: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Google's older error format, wrapped in a list, as returned for a wrong key."""
    return [{"error": {"code": code, "message": message, "status": status, "details": details}}]


BAD_KEY_BODY = legacy_error(
    400,
    "INVALID_ARGUMENT",
    "API key not valid. Please pass a valid API key.",
    [
        {
            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
            "reason": "API_KEY_INVALID",
            "domain": "googleapis.com",
        }
    ],
)


def send(client: GeminiClient) -> Any:
    return client.complete("SYSTEM", [Turn("user", "hello"), Turn("assistant", "x")], {})


def test_sends_the_right_request() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=ok_body())

    send(make_client(handler))
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == INTERACTIONS_URL
    assert request.headers["x-goog-api-key"] == KEY
    assert request.headers["Api-Revision"] == API_REVISION
    assert KEY not in str(request.url)
    body = json.loads(request.content)
    assert body == {
        "model": DEFAULT_MODEL,
        "system_instruction": "SYSTEM",
        "input": [
            {"type": "user_input", "content": [{"type": "text", "text": "hello"}]},
            {"type": "model_output", "content": [{"type": "text", "text": "x"}]},
        ],
        "response_format": {"type": "text", "mime_type": "application/json"},
        "store": False,
    }  # no temperature, no generation_config by default


def test_thinking_level_and_model_can_be_set() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=ok_body())

    client = make_client(handler, model="gemini-3.8-flash", thinking_level="low")
    send(client)
    assert seen[0]["model"] == "gemini-3.8-flash"
    assert seen[0]["generation_config"] == {"thinking_level": "low"}
    assert client.model == "gemini-3.8-flash"


def test_reads_the_answer_and_skips_thinking() -> None:
    times = iter([3.0, 4.25])
    client = make_client(
        lambda request: httpx.Response(200, json=ok_body()), timer=lambda: next(times)
    )
    reply = send(client)
    assert reply.text == GOOD
    assert reply.provider == "gemini"
    assert reply.model == "gemini-3.5-flash-lite"
    assert reply.input_tokens == 1500
    assert reply.output_tokens == 80  # 40 answer + 40 thinking, counted like Groq does
    assert reply.seconds == 1.25


def test_joins_several_answer_parts() -> None:
    body = ok_body()
    body["steps"].append(
        {"content": [{"text": " more", "type": "text"}], "type": "model_output"}
    )
    assert send(make_client(lambda request: httpx.Response(200, json=body))).text == (
        GOOD + " more"
    )


def test_missing_usage_gives_unknown_tokens() -> None:
    body = ok_body()
    del body["usage"]
    reply = send(make_client(lambda request: httpx.Response(200, json=body)))
    assert reply.input_tokens is None
    assert reply.output_tokens is None


def test_cut_off_answer_is_returned_for_the_form_check() -> None:
    body = ok_body(text='{"overall_sentiment": "pos', status="incomplete")
    reply = send(make_client(lambda request: httpx.Response(200, json=body)))
    assert reply.text == '{"overall_sentiment": "pos'


def test_empty_finished_answer_is_a_refusal() -> None:
    body = ok_body()
    body["steps"] = [{"signature": "x", "type": "thought"}]
    client = make_client(lambda request: httpx.Response(200, json=body))
    with pytest.raises(LLMRequestError, match="safety filter"):
        send(client)


@pytest.mark.parametrize("status", ["failed", "cancelled", "in_progress", None])
def test_unexpected_status_can_be_retried(status: str | None) -> None:
    body = ok_body(status=status)  # type: ignore[arg-type]
    client = make_client(lambda request: httpx.Response(200, json=body))
    with pytest.raises(ProviderUnavailableError, match="unexpected status"):
        send(client)


@pytest.mark.parametrize("body", [{"steps": "nonsense"}, [1, 2], "text"])
def test_unexpected_reply_shape_is_a_provider_problem(body: Any) -> None:
    client = make_client(lambda request: httpx.Response(200, json=body))
    with pytest.raises(ProviderUnavailableError):
        send(client)


def test_daily_limit_stops_the_provider() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=interactions_error("quota_exceeded", "daily quota"))

    with pytest.raises(ProviderExhaustedError, match="daily free limit"):
        send(make_client(handler))


def test_daily_limit_in_googles_older_format_stops_the_provider() -> None:
    body = legacy_error(
        429,
        "RESOURCE_EXHAUSTED",
        "You exceeded your current quota.",
        [
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}],
            },
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"},
        ],
    )
    with pytest.raises(ProviderExhaustedError):
        send(make_client(lambda request: httpx.Response(429, json=body)))


def test_short_rate_limit_reads_retry_after() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429, headers={"retry-after": "9"}, json=interactions_error("rate_limit_exceeded")
        )

    with pytest.raises(RateLimitedError) as info:
        send(make_client(handler))
    assert info.value.wait_s == 9.0


def test_short_rate_limit_reads_retry_delay_in_older_format() -> None:
    body = legacy_error(
        429,
        "RESOURCE_EXHAUSTED",
        "Too many requests.",
        [
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}],
            },
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"},
        ],
    )
    with pytest.raises(RateLimitedError) as info:
        send(make_client(lambda request: httpx.Response(429, json=body)))
    assert info.value.wait_s == 37.0


@pytest.mark.parametrize("header", ["Wed, 24 Dec 2026 10:00:00 GMT", "-5"])
def test_unreadable_retry_after_is_ignored(header: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429, headers={"retry-after": header}, json=interactions_error("rate_limit_exceeded")
        )

    with pytest.raises(RateLimitedError) as info:
        send(make_client(handler))
    assert info.value.wait_s is None


def test_rate_limit_without_any_wait() -> None:
    client = make_client(
        lambda request: httpx.Response(429, json=interactions_error("too_many_requests"))
    )
    with pytest.raises(RateLimitedError) as info:
        send(client)
    assert info.value.wait_s is None


def test_wrong_key_says_which_setting_to_check() -> None:
    """Real Gemini answers a wrong key with HTTP 400 in its older format (seen 2026-12-24)."""
    client = make_client(lambda request: httpx.Response(400, json=BAD_KEY_BODY))
    with pytest.raises(ProviderAuthError, match="GEMINI_API_KEY"):
        send(client)


@pytest.mark.parametrize(
    ("status", "code"), [(401, "authentication"), (403, "permission_denied")]
)
def test_auth_errors_say_which_setting_to_check(status: int, code: str) -> None:
    client = make_client(lambda request: httpx.Response(status, json=interactions_error(code)))
    with pytest.raises(ProviderAuthError, match="GEMINI_API_KEY"):
        send(client)


def test_unknown_model_is_refused_with_googles_message() -> None:
    message = "Model 'gemini-nope' not found. Did you mean 'gemini-flash-latest'?"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json=interactions_error("not_found", message))

    with pytest.raises(LLMRequestError, match="HTTP 404.*gemini-nope' not found"):
        send(make_client(handler))


def test_bad_request_is_refused_with_the_reason() -> None:
    message = "When using the steps-based API version, use step_list input format."
    client = make_client(
        lambda request: httpx.Response(400, json=interactions_error("invalid_request", message))
    )
    with pytest.raises(LLMRequestError, match="step_list"):
        send(client)


@pytest.mark.parametrize("status", [500, 503, 504])
def test_server_problems_can_be_retried(status: int) -> None:
    client = make_client(lambda request: httpx.Response(status, text="<html>oops</html>"))
    with pytest.raises(ProviderUnavailableError, match=f"HTTP {status}"):
        send(client)


def test_timeout_and_network_errors_can_be_retried() -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no internet", request=request)

    with pytest.raises(ProviderUnavailableError, match="timed out"):
        send(make_client(timeout))
    with pytest.raises(ProviderUnavailableError, match="ConnectError"):
        send(make_client(offline))


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 500])
def test_key_never_appears_in_errors(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=interactions_error("x", f"bad key {KEY} given"))

    with pytest.raises(Exception) as info:
        send(make_client(handler))
    assert KEY not in str(info.value)
    assert KEY not in repr(info.value)


def test_google_error_tolerates_odd_bodies() -> None:
    for body in [{"error": "flat"}, {"error": {"details": "x"}}, {"error": {"details": [1]}}]:
        response = httpx.Response(400, json=body)
        assert GoogleError.from_response(response).short_reason(KEY) in ("", ": flat")
    assert GoogleError.from_response(httpx.Response(400, text="not json")) == GoogleError()
    assert GoogleError.from_response(httpx.Response(400, json=[])) == GoogleError()


def test_missing_key_is_rejected_early() -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiClient("")


def test_describes_itself() -> None:
    client = make_client(lambda request: httpx.Response(200, json=ok_body()))
    assert client.provider == "gemini"
    assert client.model == DEFAULT_MODEL
    assert client.min_interval_s == 4.0


def test_works_with_the_extractor_including_a_re_ask() -> None:
    answers = iter(
        [
            httpx.Response(200, json=ok_body(text='{"overall_sentiment": "great"}')),
            httpx.Response(200, json=ok_body()),
        ]
    )
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return next(answers)

    extractor = Extractor(make_client(handler), sleep=lambda seconds: None, jitter=lambda: 0.0)
    outcome = extractor.extract("abc123def45", "some transcript text")
    assert outcome.attempts == 2
    assert outcome.extraction.model == "gemini:gemini-3.5-flash-lite"
    assert [step["type"] for step in seen[1]["input"]] == [
        "user_input",
        "model_output",
        "user_input",
    ]


# --- real network check, run by hand with: pytest -m smoke ----------------------

SMOKE_TEXT = (
    "I have used this phone for two weeks. The camera is honestly fantastic in daylight, "
    "but the battery barely lasts one day with heavy use. It also gets quite warm while "
    "gaming. For the price, I would still recommend it to most people."
)


@pytest.mark.smoke
def test_smoke_real_gemini_extraction() -> None:
    settings = Settings.from_env()
    if not settings.gemini_api_key:
        pytest.skip("GEMINI_API_KEY is not set")
    extractor = Extractor(GeminiClient(settings.gemini_api_key))
    outcome = extractor.extract("smoketest01", SMOKE_TEXT, product="Test Phone")
    report = check_evidence(outcome.extraction.result, SMOKE_TEXT)
    assert outcome.extraction.result.aspects
    assert report.verified >= 1
