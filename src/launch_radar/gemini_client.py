"""Gemini adapter for the `LLMClient` socket (M2 step 3b, ADR-0004).

Uses Google's Interactions API, which Google recommends for new projects (the older
`generateContent` stays supported as a fallback). The key travels in the
`x-goog-api-key` header, never in the URL, even though Google's own examples use `?key=`.

Facts confirmed with real calls on 2026-12-24 (API revision 2026-05-20):
- A conversation is sent as a list of steps: `user_input` and `model_output`.
- The answer is in the `model_output` steps; `thought` steps (the model's thinking) are
  skipped. Thinking tokens are reported separately and added to the output count here,
  so the numbers compare fairly with Groq, which counts them as output.
- Errors come in two formats (see `GoogleError`): the Interactions one, e.g.
  {"error": {"code": "not_found", "message": "..."}}, and Google's older one, used for a
  wrong key (HTTP 400, reason API_KEY_INVALID, the body wrapped in a list).
- A 429 that is a daily limit (code `quota_exceeded`, or a quota id containing "PerDay")
  stops the provider for the run at once; other 429s are short "slow down" signals that
  the normal backoff waits out.

Free tier for gemini-3.5-flash-lite (the user's AI Studio project, December 2026):
15 requests a minute, 250,000 tokens a minute, 500 a day, so calls are paced 4 s apart.
Free-tier inputs may be used by Google to improve its products, so only public video text
is sent (never commenter names, D5) and `store: false` asks Google not to keep a copy.
Temperature is not sent: newer Gemini models ignore it or reject related settings.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from launch_radar.llm import (
    LLMReply,
    LLMRequestError,
    ProviderAuthError,
    ProviderExhaustedError,
    ProviderUnavailableError,
    RateLimitedError,
    Turn,
)

INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION = "2026-05-20"  # pinned so a Google update cannot silently change behaviour
DEFAULT_MODEL = "gemini-3.5-flash-lite"
FREE_TIER_MIN_INTERVAL_S = 4.0  # 15 requests a minute
REQUEST_TIMEOUT_S = 90.0
MAX_REASON_CHARS = 200

ThinkingLevel = Literal["minimal", "low", "medium", "high", "xhigh"]
_STEP_TYPE = {"user": "user_input", "assistant": "model_output"}


def _retry_after(value: str | None) -> float | None:
    """The `retry-after` header in seconds, or None when missing or not a number."""
    try:
        seconds = float(value) if value is not None else -1.0
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        http: httpx.Client | None = None,
        model: str = DEFAULT_MODEL,
        thinking_level: ThinkingLevel | None = None,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not api_key:
            raise ValueError("A Gemini API key is required (set GEMINI_API_KEY in .env)")
        self._api_key = api_key
        self._http = http or httpx.Client(timeout=REQUEST_TIMEOUT_S)
        self._model = model
        self._thinking_level = thinking_level  # None: the model's own default
        self._timer = timer

    @property
    def provider(self) -> str:
        return "gemini"

    @property
    def model(self) -> str:
        return self._model

    @property
    def min_interval_s(self) -> float:
        return FREE_TIER_MIN_INTERVAL_S

    def complete(self, system: str, turns: list[Turn], schema: dict[str, Any]) -> LLMReply:
        """Send one request. `schema` is unused here: it is already in `system`."""
        body: dict[str, Any] = {
            "model": self._model,
            "system_instruction": system,
            "input": [
                {"type": _STEP_TYPE[turn.role], "content": [{"type": "text", "text": turn.text}]}
                for turn in turns
            ],
            "response_format": {"type": "text", "mime_type": "application/json"},
            "store": False,
        }
        if self._thinking_level is not None:
            body["generation_config"] = {"thinking_level": self._thinking_level}
        headers = {"x-goog-api-key": self._api_key, "Api-Revision": API_REVISION}
        began = self._timer()
        try:
            response = self._http.post(INTERACTIONS_URL, json=body, headers=headers)
        except httpx.TimeoutException:
            raise ProviderUnavailableError("gemini: request timed out") from None
        except httpx.TransportError as exc:
            raise ProviderUnavailableError(
                f"gemini: network problem ({type(exc).__name__})"
            ) from None
        seconds = round(self._timer() - began, 3)
        if response.status_code == 200:
            return self._reply(response, seconds)
        raise self._error(response)

    def _reply(self, response: httpx.Response, seconds: float) -> LLMReply:
        try:
            data = response.json()
            status = data.get("status")
            steps = data.get("steps") or []
            text = "".join(
                str(part.get("text") or "")
                for step in steps
                if step.get("type") == "model_output"
                for part in step.get("content") or []
                if part.get("type") == "text"
            )
            usage = data.get("usage") or {}
        except (ValueError, AttributeError, TypeError):
            raise ProviderUnavailableError("gemini: unexpected response shape") from None

        if status == "completed" and not text:
            # Finished but said nothing: almost always a safety filter. Asking again
            # would give the same result, so this piece is skipped (NFR-04).
            raise LLMRequestError("gemini: no answer returned (possibly a safety filter)")
        if status not in ("completed", "incomplete"):
            raise ProviderUnavailableError(f"gemini: unexpected status {status!r}")
        # "incomplete" (cut off) falls through: the partial text fails the form check,
        # and the extractor asks again.
        output = usage.get("total_output_tokens")
        thoughts = usage.get("total_thought_tokens")
        return LLMReply(
            text=text,
            provider=self.provider,
            model=str(data.get("model") or self._model),
            input_tokens=usage.get("total_input_tokens"),
            output_tokens=None if output is None and thoughts is None
            else (output or 0) + (thoughts or 0),
            seconds=seconds,
        )

    def _error(self, response: httpx.Response) -> Exception:
        status = response.status_code
        error = GoogleError.from_response(response)
        reason = error.short_reason(self._api_key)
        if status == 429 and error.is_daily_limit:
            return ProviderExhaustedError(
                "gemini: daily free limit used up; not using it again in this run"
            )
        if status == 429:
            wait_s = _retry_after(response.headers.get("retry-after"))
            return RateLimitedError(
                f"gemini: rate limited (HTTP 429){reason}",
                wait_s=wait_s if wait_s is not None else error.retry_delay_s,
            )
        if status in (401, 403) or error.is_bad_key:
            return ProviderAuthError(
                f"gemini: API key rejected (HTTP {status}); check GEMINI_API_KEY in .env"
            )
        if status >= 500:
            return ProviderUnavailableError(f"gemini: server problem (HTTP {status}){reason}")
        return LLMRequestError(f"gemini: request refused (HTTP {status}){reason}")


_DURATION = re.compile(r"^(\d+(?:\.\d+)?)s$")


@dataclass(frozen=True)
class GoogleError:
    """The useful parts of a Gemini error body, in either of Google's two formats.

    - Interactions API: {"error": {"code": "quota_exceeded", "message": "..."}}
    - Google's older format, still used by its front door (a wrong key, for example), and
      sometimes wrapped in a list: {"error": {"code": 400, "status": "INVALID_ARGUMENT",
      "message": "...", "details": [{"reason": "API_KEY_INVALID"}, {"retryDelay": "37s"},
      {"violations": [{"quotaId": "...PerDay..."}]}]}}
    """

    code: str = ""
    status: str = ""
    message: str = ""
    reasons: tuple[str, ...] = ()
    quota_ids: tuple[str, ...] = ()
    retry_delay_s: float | None = None

    @classmethod
    def from_response(cls, response: httpx.Response) -> GoogleError:
        try:
            body: Any = response.json()
        except ValueError:
            return cls()
        if isinstance(body, list) and body:
            body = body[0]
        error = body.get("error") if isinstance(body, dict) else None
        if not isinstance(error, dict):
            return cls()
        reasons: list[str] = []
        quota_ids: list[str] = []
        retry_delay_s: float | None = None
        details = error.get("details")
        for detail in details if isinstance(details, list) else []:
            if not isinstance(detail, dict):
                continue
            if detail.get("reason"):
                reasons.append(str(detail["reason"]))
            match = _DURATION.match(str(detail.get("retryDelay") or ""))
            if match:
                retry_delay_s = float(match.group(1))
            violations = detail.get("violations")
            for violation in violations if isinstance(violations, list) else []:
                if isinstance(violation, dict) and violation.get("quotaId"):
                    quota_ids.append(str(violation["quotaId"]))
        return cls(
            code=str(error.get("code") or ""),
            status=str(error.get("status") or ""),
            message=str(error.get("message") or ""),
            reasons=tuple(reasons),
            quota_ids=tuple(quota_ids),
            retry_delay_s=retry_delay_s,
        )

    @property
    def is_daily_limit(self) -> bool:
        return self.code == "quota_exceeded" or any("PerDay" in q for q in self.quota_ids)

    @property
    def is_bad_key(self) -> bool:
        return (
            self.code in ("authentication", "permission_denied")
            or "API_KEY_INVALID" in self.reasons
        )

    def short_reason(self, api_key: str) -> str:
        """': <message>' for error texts, with the key removed just in case."""
        reason = self.message or self.code or self.status
        if not reason:
            return ""
        reason = " ".join(reason.replace(api_key, "***").split())
        return f": {reason[:MAX_REASON_CHARS]}"
