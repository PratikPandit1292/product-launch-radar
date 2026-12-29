"""Groq adapter for the `LLMClient` socket (M2 step 3a, ADR-0004).

Groq's API follows the OpenAI chat-completions shape. The key travels in the
`Authorization` header, never in the URL. Free tier (checked December 2026, per model and
organization): 10 requests a minute, 100 a day, 8,000 tokens a minute, so calls are paced
6 s apart.

The form's JSON Schema is already inside the system prompt, so the request asks only for
JSON mode (`json_object`) instead of sending the schema a second time: that would double
about 1,000 tokens per call against the 8,000-a-minute limit. The answer's shape is
checked locally by Pydantic either way.

gpt-oss models "think" before answering, and the thinking counts against the answer's
length limit. With long batches (50 comments) the default thinking used almost all of it
and the answer was cut off (M3 step 5), so callers can ask for less (`reasoning_effort`).
An answer Groq reports as cut off (`finish_reason: length`) is refused at once: asking
again would only cut it off again.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Literal

import httpx

from launch_radar.llm import (
    LLMReply,
    LLMRequestError,
    ProviderAuthError,
    ProviderUnavailableError,
    RateLimitedError,
    Turn,
)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
FREE_TIER_MIN_INTERVAL_S = 6.0  # 10 requests a minute
REQUEST_TIMEOUT_S = 90.0
MAX_REASON_CHARS = 200

ReasoningEffort = Literal["low", "medium", "high"]


def parse_retry_after(value: str | None) -> float | None:
    """The `retry-after` header in seconds, or None when missing or not a number."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


class GroqClient:
    def __init__(
        self,
        api_key: str,
        http: httpx.Client | None = None,
        model: str = DEFAULT_MODEL,
        timer: Callable[[], float] = time.perf_counter,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("A Groq API key is required (set GROQ_API_KEY in .env)")
        self._api_key = api_key
        self._http = http or httpx.Client(timeout=REQUEST_TIMEOUT_S)
        self._model = model
        self._timer = timer
        self._reasoning_effort = reasoning_effort

    @property
    def provider(self) -> str:
        return "groq"

    @property
    def model(self) -> str:
        return self._model

    @property
    def min_interval_s(self) -> float:
        return FREE_TIER_MIN_INTERVAL_S

    @property
    def reasoning_effort(self) -> ReasoningEffort | None:
        return self._reasoning_effort

    def complete(self, system: str, turns: list[Turn], schema: dict[str, Any]) -> LLMReply:
        """Send one request. `schema` is unused here: it is already in `system`."""
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                *({"role": turn.role, "content": turn.text} for turn in turns),
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }
        if self._reasoning_effort is not None:
            body["reasoning_effort"] = self._reasoning_effort
        began = self._timer()
        try:
            response = self._http.post(
                GROQ_URL, json=body, headers={"Authorization": f"Bearer {self._api_key}"}
            )
        except httpx.TimeoutException:
            raise ProviderUnavailableError("groq: request timed out") from None
        except httpx.TransportError as exc:
            raise ProviderUnavailableError(
                f"groq: network problem ({type(exc).__name__})"
            ) from None
        seconds = round(self._timer() - began, 3)

        if response.status_code == 200:
            return self._reply(response, seconds)
        if response.status_code == 400 and self._error_field(response, "code") == (
            "json_validate_failed"
        ):
            # Groq rejected the model's own answer as invalid JSON. Treat it like a badly
            # filled form, so the normal "send the problems back" retry handles it.
            failed = self._error_field(response, "failed_generation") or ""
            return LLMReply(failed, self.provider, self._model, None, None, seconds)
        raise self._error(response)

    def _reply(self, response: httpx.Response, seconds: float) -> LLMReply:
        try:
            data = response.json()
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderUnavailableError("groq: unexpected response shape") from None
        if choice.get("finish_reason") == "length":
            thinking = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            raise LLMRequestError(
                f"groq: answer cut off at the length limit after "
                f"{usage.get('completion_tokens')} tokens ({thinking} spent thinking); "
                "send fewer items or ask for less reasoning"
            )
        return LLMReply(
            text=str(text),
            provider=self.provider,
            model=str(data.get("model") or self._model),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            seconds=seconds,
        )

    def _error_field(self, response: httpx.Response, name: str) -> str | None:
        try:
            value = response.json()["error"][name]
        except (ValueError, KeyError, TypeError):
            return None
        return None if value is None else str(value)

    def _reason(self, response: httpx.Response) -> str:
        """A short reason from Groq's error body, with the key removed just in case."""
        reason = self._error_field(response, "message") or self._error_field(response, "code")
        if not reason:
            return ""
        reason = " ".join(reason.replace(self._api_key, "***").split())
        return f": {reason[:MAX_REASON_CHARS]}"

    def _error(self, response: httpx.Response) -> Exception:
        status = response.status_code
        reason = self._reason(response)
        if status == 429:
            return RateLimitedError(
                f"groq: rate limited (HTTP 429){reason}",
                wait_s=parse_retry_after(response.headers.get("retry-after")),
            )
        if status in (401, 403):
            return ProviderAuthError(
                f"groq: API key rejected (HTTP {status}); check GROQ_API_KEY in .env"
            )
        if status == 498 or status >= 500:  # 498: Groq is over capacity
            return ProviderUnavailableError(f"groq: server problem (HTTP {status}){reason}")
        return LLMRequestError(f"groq: request refused (HTTP {status}){reason}")
